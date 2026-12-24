//! Deployment-aware Role running-capacity resolution and inherited config.
use crate::{Error, Result};
use num_bigint::{BigInt, BigUint, Sign};
use serde_json::{Map, Value};
use std::{cmp::Ordering, collections::HashMap};

fn positive(value: &Value) -> Option<BigUint> {
    let raw = match value {
        Value::String(value) => value.clone(),
        Value::Number(value) => value.to_string(),
        _ => return None,
    };
    if raw.is_empty() || !raw.bytes().all(|digit| digit.is_ascii_digit()) {
        return None;
    }
    let value = BigUint::parse_bytes(raw.as_bytes(), 10)?;
    (value != BigUint::from(0u8)).then_some(value)
}
/// Resource replicas use Python numeric arithmetic, including fractional floats.
/// Keep integer-only deployments exact and promote only mixed operations to f64.
#[derive(Clone, Debug)]
enum ResourceNumber {
    Integer(BigInt),
    Float(f64),
}
impl ResourceNumber {
    fn integer(value: i64) -> Self {
        Self::Integer(BigInt::from(value))
    }
    fn as_float(&self) -> Result<f64> {
        match self {
            Self::Float(value) => Ok(*value),
            Self::Integer(value) => value
                .to_string()
                .parse::<f64>()
                .ok()
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    Error::Runtime("resource integer too large to convert to float".into())
                }),
        }
    }
    fn add(&self, other: &Self) -> Result<Self> {
        if let (Self::Integer(left), Self::Integer(right)) = (self, other) {
            return Ok(Self::Integer(left + right));
        }
        Ok(Self::Float(self.as_float()? + other.as_float()?))
    }
    fn multiply(&self, other: &Self) -> Result<Self> {
        if let (Self::Integer(left), Self::Integer(right)) = (self, other) {
            return Ok(Self::Integer(left * right));
        }
        Ok(Self::Float(self.as_float()? * other.as_float()?))
    }
    fn compare(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (Self::Integer(left), Self::Integer(right)) => Some(left.cmp(right)),
            (Self::Float(left), Self::Float(right)) => left.partial_cmp(right),
            (Self::Integer(integer), Self::Float(float)) => compare_integer_float(integer, *float),
            (Self::Float(float), Self::Integer(integer)) => {
                compare_integer_float(integer, *float).map(Ordering::reverse)
            }
        }
    }
}
fn compare_integer_float(integer: &BigInt, float: f64) -> Option<Ordering> {
    if float.is_nan() {
        return None;
    }
    if float.is_infinite() {
        return Some(if float.is_sign_positive() {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    // Python compares mixed integers and floats without rounding the integer.
    let bits = float.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let mut significand = BigInt::from(if exponent == 0 {
        bits & ((1u64 << 52) - 1)
    } else {
        (bits & ((1u64 << 52) - 1)) | (1u64 << 52)
    });
    if float.is_sign_negative() {
        significand = -significand;
    }
    let shift = if exponent == 0 {
        -1074
    } else {
        exponent - 1075
    };
    Some(if shift >= 0 {
        integer.cmp(&(significand << shift as usize))
    } else {
        (integer << (-shift) as usize).cmp(&significand)
    })
}
/// Python integer true division rounds the ratio to binary64 before ceil.
/// Scale the ratio, rather than its operands, so huge finite ratios still work.
fn integer_ratio(numerator: &BigUint, denominator: &BigUint) -> Result<f64> {
    if numerator == &BigUint::from(0u8) {
        return Ok(0.0);
    }
    let mut exponent = numerator.bits() as i128 - denominator.bits() as i128;
    let below = if exponent >= 0 {
        numerator < &(denominator << exponent as usize)
    } else {
        &(numerator << (-exponent) as usize) < denominator
    };
    if below {
        exponent -= 1;
    }
    if exponent > 1023 {
        return Err(Error::Runtime(
            "resource running budget is not finite".into(),
        ));
    }
    if exponent < -1075 {
        return Ok(0.0);
    }
    let scale = 52 - exponent.max(-1022);
    let (n, d) = if scale >= 0 {
        (numerator << scale as usize, denominator.clone())
    } else {
        (numerator.clone(), denominator << (-scale) as usize)
    };
    let mut quotient = &n / &d;
    let remainder = &n % &d;
    let comparison = (remainder << 1usize).cmp(&d);
    if comparison == Ordering::Greater || (comparison == Ordering::Equal && quotient.bit(0)) {
        quotient += 1u8;
    }
    let mut significand = u64::try_from(quotient)
        .map_err(|_| Error::Runtime("resource running budget is not finite".into()))?;
    if exponent < -1022 {
        return Ok(f64::from_bits(significand));
    }
    if significand == 1u64 << 53 {
        significand >>= 1;
        exponent += 1;
    }
    if exponent > 1023 {
        return Err(Error::Runtime(
            "resource running budget is not finite".into(),
        ));
    }
    Ok(f64::from_bits(
        (((exponent + 1023) as u64) << 52) | (significand - (1u64 << 52)),
    ))
}
fn resource_number(value: Option<&Value>, default: i64) -> Result<ResourceNumber> {
    match value {
        None => Ok(ResourceNumber::integer(default)),
        Some(Value::Bool(value)) => Ok(ResourceNumber::integer(i64::from(*value))),
        Some(Value::Number(value)) => {
            if let Some(integer) = BigInt::parse_bytes(value.to_string().as_bytes(), 10) {
                Ok(ResourceNumber::Integer(integer))
            } else {
                value.as_f64().map(ResourceNumber::Float).ok_or_else(|| {
                    Error::Runtime("resource replica budgets must be numeric".into())
                })
            }
        }
        _ => Err(Error::Runtime(
            "resource replica budgets must be numeric".into(),
        )),
    }
}
fn merge(base: &mut Map<String, Value>, override_value: &Map<String, Value>) {
    for (key, value) in override_value {
        if let (Some(Value::Object(old)), Value::Object(new)) = (base.get_mut(key), value) {
            merge(old, new);
        } else {
            base.insert(key.clone(), value.clone());
        }
    }
}
pub fn resolve_role_config(
    name: &str,
    global: &Map<String, Value>,
) -> Result<Option<Map<String, Value>>> {
    fn walk(
        name: &str,
        global: &Map<String, Value>,
        visited: &mut Vec<String>,
    ) -> Result<Option<Map<String, Value>>> {
        if visited.iter().any(|old| old == name) {
            visited.push(name.into());
            return Err(Error::Runtime(format!(
                "role config inheritance cycle [{}]",
                visited.join(" -> ")
            )));
        }
        let Some(raw) = global.get(name).filter(|value| !value.is_null()) else {
            return Ok(None);
        };
        let own = raw.as_object().ok_or_else(|| {
            Error::Runtime(format!("role configuration {name:?} must be an object"))
        })?;
        let parent = own.get("__extends__").filter(|value| super_truthy(value));
        let Some(parent) = parent else {
            return Ok(Some(own.clone()));
        };
        let parent = parent
            .as_str()
            .ok_or_else(|| Error::Runtime("__extends__ must name a role".into()))?;
        visited.push(name.into());
        let inherited = walk(parent, global, visited)?;
        visited.pop();
        let mut inherited = inherited.unwrap_or_default();
        let mut overrides = own.clone();
        overrides.remove("__extends__");
        merge(&mut inherited, &overrides);
        Ok(Some(inherited))
    }
    walk(name, global, &mut vec![])
}
use crate::support::value::python_truthy as super_truthy;
pub fn resolve_running_limit(
    name: &str,
    config: &Value,
    global: &Value,
    resource: &Value,
) -> Result<BigUint> {
    let config = config
        .as_object()
        .ok_or_else(|| Error::Runtime("role config must be an object".into()))?;
    let global = global
        .as_object()
        .ok_or_else(|| Error::Runtime("global config must be an object".into()))?;
    let resources = resource
        .get("resources")
        .unwrap_or(resource)
        .as_object()
        .ok_or_else(|| Error::Runtime("resource config must be an object".into()))?;
    let auto = Value::String("auto".into());
    let configured = config.get("max_running_requests").unwrap_or(&auto);
    if configured != &auto {
        return positive(configured).ok_or_else(|| {
            Error::Runtime("max_running_requests must be a positive integer or auto".into())
        });
    }
    let mut replicas: HashMap<String, ResourceNumber> = HashMap::new();
    if let Some(groups) = resources.get("resource_groups") {
        for group in groups
            .as_array()
            .ok_or_else(|| Error::Runtime("resource_groups must be an array".into()))?
        {
            let minimum = resource_number(group.get("min_group_count"), 1)?;
            if let Some(roles) = group.get("roles") {
                for role in roles
                    .as_array()
                    .ok_or_else(|| Error::Runtime("resource roles must be an array".into()))?
                {
                    let role_name = role.get("name").and_then(Value::as_str).ok_or_else(|| {
                        Error::Runtime("resource role is missing its name".into())
                    })?;
                    let count = resource_number(
                        role.get("resource").and_then(|value| value.get("replicas")),
                        1,
                    )?;
                    let total = replicas
                        .entry(role_name.into())
                        .or_insert_with(|| ResourceNumber::integer(0));
                    *total = total.add(&count.multiply(&minimum)?)?;
                }
            }
        }
    }
    let mut capacities = vec![];
    for (role_name, role_config) in global {
        if !role_config.is_object() || !replicas.is_empty() && !replicas.contains_key(role_name) {
            continue;
        }
        let role_config = resolve_role_config(role_name, global)?.unwrap_or_default();
        if let Some(maximum) = role_config
            .get("backend_params")
            .and_then(|value| value.get("max_running_requests"))
            .and_then(positive)
        {
            capacities.push(
                ResourceNumber::Integer(BigInt::from(maximum)).multiply(
                    &replicas
                        .get(role_name)
                        .cloned()
                        .unwrap_or_else(|| ResourceNumber::integer(1)),
                )?,
            );
        }
    }
    if let Some(maximum) = config
        .get("backend_params")
        .and_then(|value| value.get("max_running_requests"))
        .and_then(positive)
    {
        return Ok(maximum);
    }
    let reference = capacities
        .into_iter()
        .reduce(|smallest, next| {
            if next.compare(&smallest) == Some(Ordering::Less) {
                next
            } else {
                smallest
            }
        })
        .unwrap_or_else(|| {
            ResourceNumber::integer(crate::hyperparams::roles::DEFAULT_AUTO_RUNNING_REQUESTS)
        });
    let divisor = replicas
        .get(name)
        .cloned()
        .filter(|value| value.compare(&ResourceNumber::integer(1)) == Some(Ordering::Greater))
        .unwrap_or_else(|| ResourceNumber::integer(1));
    let ratio = match (&reference, &divisor) {
        (ResourceNumber::Integer(reference), ResourceNumber::Integer(divisor)) => {
            let ratio = integer_ratio(reference.magnitude(), divisor.magnitude())?;
            if reference.sign() == Sign::Minus {
                -ratio
            } else {
                ratio
            }
        }
        _ => reference.as_float()? / divisor.as_float()?,
    };
    let ceiling = ratio.ceil();
    if !ceiling.is_finite() {
        return Err(Error::Runtime(
            "resource running budget is not finite".into(),
        ));
    }
    let ceiling = format!("{ceiling:.0}").parse::<BigInt>().map_err(|_| {
        Error::Runtime("resource running budget cannot be converted to an integer".into())
    })?;
    Ok(ceiling
        .to_biguint()
        .unwrap_or_else(|| BigUint::from(1u8))
        .max(BigUint::from(1u8)))
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn false_inheritance_values_preserve_own_configuration() {
        // The Python resolver checks `if not parent_name` before using it as
        // a role name; floating zero and negative zero are also false.
        for parent in [
            Value::Null,
            json!(false),
            json!(0),
            json!(0.0),
            json!(-0.0),
            json!(""),
            json!([]),
            json!({}),
        ] {
            let own = json!({"__extends__": parent, "backend_params": {"max_running_requests": 3}});
            let global = json!({"worker": own});
            assert_eq!(
                resolve_role_config("worker", global.as_object().unwrap()).unwrap(),
                Some(own.as_object().unwrap().clone())
            );
        }
    }
    #[test]
    fn automatic_integer_budget_preserves_python_true_division_rounding() {
        for (maximum, replicas, expected) in [
            (
                (BigUint::from(1u8) << 53usize) + 1u8,
                BigUint::from(1u8),
                "9007199254740992",
            ),
            (
                BigUint::from(1u8) << 2000usize,
                BigUint::from(1u8) << 1999usize,
                "2",
            ),
        ] {
            let maximum: Value = serde_json::from_str(&maximum.to_string()).unwrap();
            let replicas: Value = serde_json::from_str(&replicas.to_string()).unwrap();
            let resources = json!({"resource_groups":[{"roles":[
                {"name":"entry","resource":{"replicas":replicas}}, {"name":"worker"}
            ]}]});
            let global = json!({"worker":{"backend_params":{"max_running_requests":maximum}}});
            assert_eq!(
                resolve_running_limit("entry", &json!({}), &global, &resources)
                    .unwrap()
                    .to_string(),
                expected
            );
        }
        // Exercise ties, subnormal rounding and normal exponent boundaries.
        assert_eq!(
            integer_ratio(&BigUint::from(3u8), &(BigUint::from(1u8) << 1075usize))
                .unwrap()
                .to_bits(),
            2
        );
        assert_eq!(
            integer_ratio(&BigUint::from(1u8), &(BigUint::from(1u8) << 1075usize))
                .unwrap()
                .to_bits(),
            0
        );
        assert_eq!(
            integer_ratio(&BigUint::from(3u8), &BigUint::from(2u8)).unwrap(),
            1.5
        );
    }
    #[test]
    fn explicit_limits_accept_only_positive_ascii_integer_budgets() {
        for raw in [
            json!(1),
            json!("00064"),
            json!("18446744073709551616000000000000000000000"),
        ] {
            assert!(resolve_running_limit(
                "entry",
                &json!({"max_running_requests":raw}),
                &json!({}),
                &json!({})
            )
            .is_ok());
        }
        for raw in [
            json!(true),
            json!(0),
            json!(-1),
            json!(1.5),
            json!("64.0"),
            json!("１２"),
            json!("${UNRESOLVED}"),
        ] {
            assert!(resolve_running_limit(
                "entry",
                &json!({"max_running_requests":raw}),
                &json!({}),
                &json!({})
            )
            .is_err());
        }
    }
    #[test]
    fn auto_budget_resolves_deployed_templates_replicas_and_own_backend_override() {
        let global = json!({"template":{"backend_params":{"max_running_requests":100,"other":1}},"worker":{"__extends__":"template","backend_params":{"max_running_requests":"8"}},"entry":{}});
        let resources = json!({"resources":{"resource_groups":[{"min_group_count":2,"roles":[{"name":"entry","resource":{"replicas":3}},{"name":"worker","resource":{"replicas":2}}]}]}});
        assert_eq!(
            resolve_running_limit("entry", &json!({}), &global, &resources)
                .unwrap()
                .to_string(),
            "6"
        );
        assert_eq!(
            resolve_running_limit(
                "entry",
                &json!({"backend_params":{"max_running_requests":7}}),
                &global,
                &resources
            )
            .unwrap()
            .to_string(),
            "7"
        );
        assert_eq!(
            resolve_role_config("worker", global.as_object().unwrap())
                .unwrap()
                .unwrap()["backend_params"]["other"],
            json!(1)
        );
        assert_eq!(
            resolve_running_limit("entry", &json!({}), &json!({}), &json!({}))
                .unwrap()
                .to_string(),
            "16"
        );
    }
    #[test]
    fn auto_budget_preserves_fractional_replica_and_group_arithmetic() {
        // Expected values come from the existing Python resolve_running_limit.
        for (minimum, entry, worker, maximum, expected) in [
            (json!(1), json!(1.5), json!(1.0), 10, "7"),
            (json!(1.5), json!(1.0), json!(2.0), 10, "20"),
            (json!(1), json!(1), json!(0.1), 10, "1"),
            (json!(1), json!(1.5), json!(1), 16, "11"),
            (json!(1), json!(1), json!(-1.5), 10, "1"),
        ] {
            let resources = json!({"resources":{"resource_groups":[{
                "min_group_count":minimum,"roles":[
                    {"name":"entry","resource":{"replicas":entry}},
                    {"name":"worker","resource":{"replicas":worker}}
                ]
            }]}});
            let global =
                json!({"entry":{},"worker":{"backend_params":{"max_running_requests":maximum}}});
            assert_eq!(
                resolve_running_limit("entry", &json!({}), &global, &resources)
                    .unwrap()
                    .to_string(),
                expected
            );
        }
        // Comparing a mixed budget must not round its integer side to f64.
        let integer = ResourceNumber::Integer("9007199254740993".parse().unwrap());
        let float = ResourceNumber::Float(9007199254740992.0);
        assert_eq!(integer.compare(&float), Some(Ordering::Greater));
        assert_eq!(float.compare(&integer), Some(Ordering::Less));
    }
    #[test]
    fn inheritance_cycles_error_and_missing_parents_keep_own_config() {
        assert!(resolve_running_limit(
            "entry",
            &json!({}),
            &json!({"one":{"__extends__":"two"},"two":{"__extends__":"one"}}),
            &json!({})
        )
        .is_err());
        assert_eq!(resolve_role_config("one",json!({"one":{"__extends__":"missing","backend_params":{"max_running_requests":3}}}).as_object().unwrap()).unwrap().unwrap()["backend_params"]["max_running_requests"],json!(3));
    }
}
