use super::float;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Clone, Debug)]
pub struct TDigest {
    pub delta: f64,
    centroids: Vec<(f64, f64)>,
    buffer: Vec<(f64, f64)>,
    total: f64,
}
impl Default for TDigest {
    fn default() -> Self {
        Self::new(100.0)
    }
}
impl TDigest {
    pub fn new(delta: f64) -> Self {
        Self {
            delta,
            centroids: vec![],
            buffer: vec![],
            total: 0.0,
        }
    }
    pub fn add(&mut self, x: f64, weight: f64) {
        if weight <= 0.0 || !x.is_finite() {
            return;
        }
        self.buffer.push((x, weight));
        self.total += weight;
        if self.buffer.len() > 32usize.max(self.delta as usize) {
            self.compress();
        }
    }
    pub fn merge(&mut self, other: &Self) {
        self.buffer.extend(&other.centroids);
        self.buffer.extend(&other.buffer);
        self.total += other.total;
        self.compress();
    }
    pub fn compress(&mut self) {
        self.centroids.append(&mut self.buffer);
        if self.centroids.len() <= 1 {
            return;
        }
        self.centroids.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out = Vec::with_capacity(self.centroids.len());
        let mut cum = 0.0;
        let (mut mean, mut weight) = self.centroids[0];
        for &(m, w) in &self.centroids[1..] {
            let q = if self.total > 0.0 {
                (cum + weight * 0.5) / self.total
            } else {
                0.0
            };
            let limit = (4.0 * self.total * q * (1.0 - q) / self.delta).max(1.0);
            if weight + w <= limit {
                mean = (mean * weight + m * w) / (weight + w);
                weight += w;
            } else {
                out.push((mean, weight));
                cum += weight;
                mean = m;
                weight = w;
            }
        }
        out.push((mean, weight));
        self.centroids = out;
    }
    pub fn quantile(&mut self, q: f64) -> f64 {
        if !self.buffer.is_empty() {
            self.compress();
        }
        if self.centroids.is_empty() {
            return f64::NAN;
        }
        if self.centroids.len() == 1 {
            return self.centroids[0].0;
        }
        let target = q.clamp(0.0, 1.0) * self.total;
        let mut cum = 0.0;
        for (i, &(mean, weight)) in self.centroids.iter().enumerate() {
            let center = cum + weight * 0.5;
            if target <= center {
                if i == 0 {
                    return mean;
                }
                let (prev, pw) = self.centroids[i - 1];
                let span = center - (cum - pw * 0.5);
                if span <= 0.0 {
                    return mean;
                }
                return prev + (target - (cum - pw * 0.5)) / span * (mean - prev);
            }
            cum += weight;
        }
        self.centroids.last().unwrap().0
    }
    pub fn to_value(&mut self) -> Value {
        if !self.buffer.is_empty() {
            self.compress();
        }
        json!({"delta":float::value(self.delta),"centroids":self.centroids.iter().map(|(m,w)| (float::value(*m),float::value(*w))).collect::<Vec<_>>()})
    }
    pub fn from_value(v: &Value) -> Result<Self, serde_json::Error> {
        let raw: Vec<(Value, Value)> =
            serde_json::from_value(v.get("centroids").cloned().unwrap_or_else(|| json!([])))?;
        let centroids = raw
            .into_iter()
            .map(|(m, w)| {
                let m = float::number(&m).ok_or_else(|| {
                    <serde_json::Error as serde::de::Error>::custom("invalid centroid mean")
                })?;
                let w = float::number(&w).ok_or_else(|| {
                    <serde_json::Error as serde::de::Error>::custom("invalid centroid weight")
                })?;
                Ok((m, w))
            })
            .collect::<Result<Vec<_>, serde_json::Error>>()?;
        Ok(Self {
            delta: v.get("delta").and_then(float::number).unwrap_or(100.0),
            total: centroids.iter().map(|c| c.1).sum(),
            centroids,
            buffer: vec![],
        })
    }
}
#[derive(Clone, Debug)]
pub struct RunningStat {
    pub count: u64,
    pub total: f64,
    pub vmin: f64,
    pub vmax: f64,
    pub digest: TDigest,
}
impl Default for RunningStat {
    fn default() -> Self {
        Self {
            count: 0,
            total: 0.0,
            vmin: f64::INFINITY,
            vmax: f64::NEG_INFINITY,
            digest: TDigest::default(),
        }
    }
}
impl RunningStat {
    pub fn add(&mut self, x: f64) {
        if !x.is_finite() {
            return;
        }
        self.add_scalar(x);
        self.digest.add(x, 1.0);
    }
    pub fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        self.merge_scalar(other);
        self.digest.merge(&other.digest);
    }
    pub(crate) fn add_scalar(&mut self, x: f64) {
        if !x.is_finite() {
            return;
        }
        self.count += 1;
        self.total += x;
        self.vmin = self.vmin.min(x);
        self.vmax = self.vmax.max(x);
    }
    pub(crate) fn merge_scalar(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        self.count += other.count;
        self.total += other.total;
        self.vmin = self.vmin.min(other.vmin);
        self.vmax = self.vmax.max(other.vmax);
    }
    pub fn avg(&self) -> f64 {
        if self.count > 0 {
            self.total / self.count as f64
        } else {
            0.0
        }
    }
    pub fn pct(&mut self, q: f64) -> f64 {
        self.digest.quantile(q)
    }
    pub fn to_value(&mut self) -> Value {
        json!({"count":self.count,"total":float::value(self.total),"vmin":float::value(if self.count>0{self.vmin}else{0.0}),"vmax":float::value(if self.count>0{self.vmax}else{0.0}),"digest":self.digest.to_value()})
    }
    pub fn from_value(v: &Value) -> Result<Self, serde_json::Error> {
        let count = v.get("count").and_then(Value::as_u64).unwrap_or(0);
        Ok(Self {
            count,
            total: v.get("total").and_then(float::number).unwrap_or(0.0),
            vmin: if count == 0 {
                f64::INFINITY
            } else {
                v.get("vmin")
                    .and_then(float::number)
                    .unwrap_or(f64::INFINITY)
            },
            vmax: if count == 0 {
                f64::NEG_INFINITY
            } else {
                v.get("vmax")
                    .and_then(float::number)
                    .unwrap_or(f64::NEG_INFINITY)
            },
            digest: TDigest::from_value(v.get("digest").unwrap_or(&Value::Null))?,
        })
    }
}
impl Serialize for RunningStat {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.clone().to_value().serialize(s)
    }
}
impl<'de> Deserialize<'de> for RunningStat {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::from_value(&Value::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod overflow_tests {
    use super::*;
    #[test]
    fn overflowed_stat_total_and_digest_centroids_roundtrip() {
        let mut stat = RunningStat::default();
        stat.add(1e308);
        stat.add(1e308);
        let raw = stat.to_value();
        let restored = RunningStat::from_value(&raw).unwrap();
        assert_eq!(restored.count, 2);
        assert_eq!(restored.total, f64::INFINITY);
        assert_eq!(
            stat.digest.clone().quantile(0.5),
            restored.digest.clone().quantile(0.5)
        );
    }
}
