# TypiCD: Cognitive Diagnosis via Problem-Type-Guided Bias Correction

This is the official PyTorch implementation for the paper "TypiCD: Cognitive Diagnosis via Problem-Type-Guided Bias Correction".

## 💡 Introduction

Cognitive Diagnosis (CD) aims to infer students' latent knowledge states from their interactions with educational problems. However, existing CD models often overlook the semantic structure of the problems themselves, particularly problem-type , which encodes key behavioral and cognitive differences. 

To address this, we propose TypiCD, a novel framework that treats problem-type as a structural signal for identifying and correcting systemic biases in student-problem interactions. TypiCD is the first CD framework to explicitly integrate problem-type modeling as a core architectural element and achieve full-state bias correction for heterogeneous interaction types.

### Key Contributions:
- **Problem-type Contingency Module:** Dynamically estimates guessing and slipping tendencies based on problem formats.
- **Distinguishability Scoring Module:** Reweights interactions based on how problem-type and difficulty jointly shape diagnostic value.
- **Integrity-aware Scoring Module:** Quantifies semantic uncertainty induced by partial/missing type annotations.
- **Propensity Scoring Module:** Uses problem-type semantics to estimate the likelihood of observation, allowing counterfactual error interpolation over unobserved data.


