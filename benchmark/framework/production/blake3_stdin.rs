//! Optional offline verifier: link the same pinned BLAKE3 crate from the build.
use std::io::Read;
fn main() {
    let mut input = Vec::new();
    std::io::stdin().read_to_end(&mut input).unwrap();
    println!("{}", blake3::hash(&input).to_hex());
}
