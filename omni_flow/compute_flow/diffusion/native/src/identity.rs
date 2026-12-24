//! Versioned Compute identity encoding shared by admission and program owners.
use blake2::{digest::{core_api::{Buffer, UpdateCore, VariableOutputCore}, Output}, Blake2bVarCore};
use serde_json::{json, Value};
pub const SCHEMA: &str = "omni-flow/diffusion-v2/identity/v1";
pub fn digest_bytes(bytes:&[u8])->String {
    let mut core=Blake2bVarCore::new_with_params(&[],b"omni.diffusionv2",0,32);
    let mut buffer=Buffer::<Blake2bVarCore>::default();
    buffer.digest_blocks(bytes,|blocks|core.update_blocks(blocks));
    let mut output=Output::<Blake2bVarCore>::default();
    core.finalize_variable_core(&mut buffer,&mut output);
    output[..32].iter().map(|byte|format!("{byte:02x}")).collect()
}
pub fn digest(namespace:&str,parts:Value)->String {
    digest_bytes(&serde_json::to_vec(&json!(["tuple",[
        ["str",SCHEMA],["str",namespace],parts
    ]])).expect("canonical tree contains JSON values"))
}
pub fn rng_values(generation:Value,seed:Value,stream:&str,start:u64,count:usize)->Result<Vec<u64>,String> {
    start.checked_add(u64::try_from(count).map_err(|_|"RNG reservation count overflow")?)
        .ok_or("RNG reservation counter overflow")?;
    let mut values=Vec::new();
    values.try_reserve_exact(count).map_err(|error|format!("RNG reservation allocation failed: {error}"))?;
    for offset in 0..count {
        let material=json!(["tuple",[generation,seed,["str",stream],["int",(start+offset as u64).to_string()]]]);
        let hash=digest("diffusion-v2/rng-value",material);
        values.push(u64::from_str_radix(&hash[..16],16).expect("native digest is hexadecimal"));
    }
    Ok(values)
}
pub fn float_hex(value:f64)->Result<String,&'static str> {
    if !value.is_finite() {return Err("non-finite floats are not canonical")}
    let bits=value.to_bits();let sign=if bits>>63==1 {"-"}else{""};
    let exp=((bits>>52)&0x7ff) as i32;let mantissa=bits&((1u64<<52)-1);
    if exp==0 && mantissa==0 {return Ok(format!("{sign}0x0.0p+0"))}
    let exponent=if exp==0 {-1022}else{exp-1023};
    Ok(format!("{sign}0x{}.{mantissa:013x}p{exponent:+}",if exp==0 {0}else{1}))
}
