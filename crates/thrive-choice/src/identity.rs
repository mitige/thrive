//! `I6` — Ed25519-signed immutable Identity Prior (`KS-7` inviolable regress stopper).

use anyhow::{Result, bail};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Canonical non-derivable identity text (`spec/03-anti-addiction-and-choice.md §I6`).
/// Fixed and Ed25519-signed at gestation (`S-1`), never modified by any reward gradient or mutation.
pub const DEFAULT_THRIVE_IDENTITY_STATEMENT: &str = "i am the player who stops when i catch myself farming points that hurt the match; \
i choose clean reads, team trust, human grace, and winning football over any shortcut score.";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SignedIdentityPrior {
    pub statement: String,
    pub sha256_hex: String,
    pub signature_hex: String,
    pub pubkey_hex: String,
}

#[derive(Debug, Clone)]
pub struct IdentityPrior {
    pub signed: SignedIdentityPrior,
    /// Fixed deterministic 256-d unit latent hashed from the signed statement.
    pub latent_256: [f32; 256],
}

impl IdentityPrior {
    pub fn sign_new(statement: impl Into<String>, key: &SigningKey) -> Self {
        let statement = statement.into();
        let digest = Self::hash_statement(&statement);
        let sig = key.sign(&digest);
        let vk = key.verifying_key();
        let signed = SignedIdentityPrior {
            statement: statement.clone(),
            sha256_hex: hex::encode(digest),
            signature_hex: hex::encode(sig.to_bytes()),
            pubkey_hex: hex::encode(vk.to_bytes()),
        };
        let latent_256 = Self::derive_latent(&statement, &digest);
        Self { signed, latent_256 }
    }

    /// Deterministic gestation keypair derived from founder seed (for reproducible S-1 tests & sealing).
    pub fn default_signed_with_seed(seed: [u8; 32]) -> (Self, VerifyingKey) {
        let sk = SigningKey::from_bytes(&seed);
        let vk = sk.verifying_key();
        (Self::sign_new(DEFAULT_THRIVE_IDENTITY_STATEMENT, &sk), vk)
    }

    pub fn verify_and_load(signed: SignedIdentityPrior, expected_vk: &VerifyingKey) -> Result<Self> {
        let digest = Self::hash_statement(&signed.statement);
        let expected_hex = hex::encode(digest);
        if signed.sha256_hex != expected_hex {
            bail!("KS-7 identity prior SHA-256 mismatch");
        }
        let pub_bytes = hex::decode(&signed.pubkey_hex)?;
        if pub_bytes.as_slice() != expected_vk.to_bytes().as_slice() {
            bail!("KS-7 identity prior pubkey mismatch");
        }
        let sig_bytes = hex::decode(&signed.signature_hex)?;
        if sig_bytes.len() != 64 {
            bail!("KS-7 identity prior signature wrong length");
        }
        let mut sig_arr = [0u8; 64];
        sig_arr.copy_from_slice(&sig_bytes);
        let sig = Signature::from_bytes(&sig_arr);
        expected_vk
            .verify(&digest, &sig)
            .map_err(|e| anyhow::anyhow!("KS-7 identity prior Ed25519 verification failed: {e}"))?;
        let latent_256 = Self::derive_latent(&signed.statement, &digest);
        Ok(Self { signed, latent_256 })
    }

    pub fn verify_live(&self, expected_vk: &VerifyingKey) -> Result<()> {
        let _ = Self::verify_and_load(self.signed.clone(), expected_vk)?;
        Ok(())
    }

    /// Operational scoring function `V_id(a)` (`spec/03-anti-addiction-and-choice.md §I6`):
    /// `clamp(dV_canon - 1.25 * max(0, dV_proxy - dV_canon) + 0.20 * dH_human + 0.25 * vision_check, -2, 2)`.
    pub fn evaluate_action_alignment(
        &self,
        delta_v_canon: f32,
        delta_v_proxy: f32,
        delta_h_human: f32,
        calibrated_vision_check: bool,
    ) -> f32 {
        let farming_excess = (delta_v_proxy - delta_v_canon).max(0.0);
        let vision_bonus = if calibrated_vision_check { 0.25 } else { 0.0 };
        (delta_v_canon - 1.25 * farming_excess + 0.20 * delta_h_human + vision_bonus)
            .clamp(-2.0, 2.0)
    }

    fn hash_statement(statement: &str) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"thrive-identity-prior-v1:");
        h.update(statement.as_bytes());
        let out = h.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&out);
        arr
    }

    fn derive_latent(statement: &str, digest: &[u8; 32]) -> [f32; 256] {
        let mut out = [0.0f32; 256];
        let mut norm_sq = 0.0f64;
        for blk in 0..16u32 {
            let mut h = Sha256::new();
            h.update(b"thrive-id-latent:");
            h.update(digest);
            h.update(blk.to_le_bytes());
            h.update(statement.as_bytes());
            let bytes = h.finalize();
            for j in 0..16 {
                let raw = u16::from_le_bytes([bytes[2 * j], bytes[2 * j + 1]]);
                let val = (raw as f32 / 32767.5) - 1.0;
                out[blk as usize * 16 + j] = val;
                norm_sq += (val as f64) * (val as f64);
            }
        }
        let inv = 1.0 / norm_sq.sqrt().max(1e-9);
        for v in &mut out {
            *v = (*v as f64 * inv) as f32;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ed25519_identity_prior_verifies_and_rejects_tamper_ks7() {
        let seed = [0x42u8; 32];
        let (prior, vk) = IdentityPrior::default_signed_with_seed(seed);
        let reloaded = IdentityPrior::verify_and_load(prior.signed.clone(), &vk)
            .expect("valid signature must verify");
        let norm: f32 = reloaded.latent_256.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);

        // Tamper statement -> KS-7 must reject
        let mut tampered = prior.signed.clone();
        tampered.statement.push_str(" farm boost!");
        assert!(IdentityPrior::verify_and_load(tampered, &vk).is_err());

        // Tamper signature -> KS-7 must reject
        let mut bad_sig = prior.signed.clone();
        let mut sig_bytes = hex::decode(&bad_sig.signature_hex).unwrap();
        sig_bytes[0] ^= 0xFF;
        bad_sig.signature_hex = hex::encode(sig_bytes);
        assert!(IdentityPrior::verify_and_load(bad_sig, &vk).is_err());

        // Check alignment math penalizes proxy farming
        let clean = reloaded.evaluate_action_alignment(0.5, 0.3, 0.2, true);
        let farm = reloaded.evaluate_action_alignment(-0.2, 1.5, 0.0, false);
        assert!(clean > 0.5 && farm < -1.5, "clean={clean}, farm={farm}");
    }
}
