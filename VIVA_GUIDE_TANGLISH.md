# DK-SOFNN Project — Viva Guide (Tanglish)

> **Project Full Name:** Data-Knowledge-Driven Self-Organizing Fuzzy Neural Network (DK-SOFNN)  
> **Dataset:** Combined Cycle Power Plant (CCPP) — AT, V, AP, RH → PE (MW) predict pannradhu  
> **Purpose:** Insufficient target data irukumbodhu, source domain knowledge use panni accurate prediction

---

## 1. Project Enna Pathi (Project Overview)

**Enna panrom?**  
Oru power plant-la hourly electrical energy output (PE - MegaWatt) predict panrom. Namakku 4 inputs irukku:
- **AT** — Ambient Temperature (velipura veppanilai)
- **V** — Exhaust Vacuum
- **AP** — Ambient Pressure
- **RH** — Relative Humidity

**Problem Enna?**  
Target domain-la data kuvadam (insufficient). Adhanala source domain data + expert knowledge use panni, target domain-la better prediction seyyrom.

**Solution:**  
DK-SOFNN — Fuzzy rules use pannrom, self-organizing (automatically grow/prune rules), knowledge + data cooperative ga work pannrom.

---

## 2. Architecture — 5-Layer FNN (Fuzzy Neural Network)

**`class FNN` / `class DKSOFNN` — ippo idhu enna panrom?**

FNN-la 5 layers irukku:

| Layer | Enna Panrom | Equation |
|-------|-------------|----------|
| Layer 1 | Input layer — AT, V, AP, RH values receive pannrom | — |
| Layer 2 | Membership layer — Gaussian function use panni, each input eppaddi rule-ku fit aagudhu nu calculate pannrom | Eq. (2): φ = exp(−(x−c)² / 2σ²) |
| Layer 3 | Rule layer — Each rule-la all inputs multiply pannrom (AND operation) | Eq. (3): u_k = Π φ_{k,p} |
| Layer 4 | Normalize layer — Each rule-oda weight, total weight-la divide pannrom | Eq. (4): v_k = u_k / Σu |
| Layer 5 | Output layer — Weighted sum → final prediction | Eq. (5): y = Σ w_k · v_k |

**Viva Q: "FNN layer explain pannunga?"**  
> "Sir, Layer 1 input receive pannrom, Layer 2-la Gaussian membership function use panni each input-ku each rule-oda match calculate pannrom. Layer 3-la product eduthu rule firing strength kaanpom. Layer 4-la normalize pannrom. Layer 5-la weighted sum panni output kudupom."

---

## 3. `compute_layers(x)` Method

```
FNN class-la irukku. Oru sample x kuduthal, 5 layers through pass pannitu prediction return pannrom.
```

**Tanglish explanation:**  
- `x` input varudhu (e.g., [AT=25, V=50, AP=1010, RH=60])  
- Normalize aachu, [0,1] range-la irukku  
- **Layer 2:** Each rule-oda center `c` irundhu x-ku distance calculate pannrom, Gaussian formula apply pannrom — idhu membership value  
- **Layer 3:** All 4 features-oda membership values multiply pannrom — idhu oru rule eppaddi fire aagudhu nu kaaduthu  
- **Layer 4:** Normalize pannrom — total 1 aaganum  
- **Layer 5:** Each rule-oda weight * normalized firing → sum pannrom → final output  
- Return: `(y_pred, v, u)` — prediction, normalized strengths, raw strengths

---

## 4. `train_source_model()` — Source FNN Training

**Enna panrom?**  
Source domain-la (1500 samples) FNN-a train pannrom. SGD (Stochastic Gradient Descent) use pannrom.

**Parameters:**
- `epochs = 300` (I = 300, paper-la irukku)  
- `lr = 0.1` (λ_S = 0.1, learning rate)

**Backpropagation — 3 equations:**

| Update | Formula | Tanglish |
|--------|---------|---------|
| Eq.(7) Weight | Δw = −λ·e·v | Error * firing strength → weight adjust pannrom |
| Eq.(8) Center | Δc = −λ·e·(dy/du)·u·(x−c)/σ² | Center-a error direction-la move pannrom |
| Eq.(9) Width | Δσ = −λ·e·(dy/du)·u·(x−c)²/σ³ | Gaussian width-a adjust pannrom |

**Viva Q: "Training eppaddi panreenga?"**  
> "Source data-la, oru sample eduthu forward pass pannrom, error calculate pannrom. Adha based-a 3 gradients calculate panni weights, centers, widths update pannrom. Idhu 300 epochs repeat aagum."

---

## 5. `calculate_source_indexes()` — Knowledge Mining (R, M, C)

**Enna panrom?**  
Each rule eppaddi useful nu 3 indexes calculate pannrom.

### R — Similarity Index (Eq. 10)
```
R_l = average correlation of rule l with all other rules
```
**Tanglish:** Rule l, maththa rules-oda similar-a irukka? Similar-a irunthal, idhu redundant rule. `R_l` high → rule similar → pruning candidate.

### M — Sensitivity Index (Eq. 11)
```
M_l = average activation of rule l / total activations
```
**Tanglish:** Rule l eppoodu fire aagudhu? Average firing strength. `M_l` low → rule rarely fires → less sensitive.

### C — Contribution Index (Eq. 12)
```
C_l = |correlation between rule l activation and prediction error|
```
**Tanglish:** Rule l fire aagum podhu error kudaiya vary aagudhaa? High C → rule important, error-a reduce pannudu.

**Viva Q: "R, M, C enna?"**  
> "R is Similarity — rule edhaavadhu maththa rule-oda overlap pannirukkaa nu. M is Sensitivity — rule eppoodu activate aagudhu nu. C is Contribution — rule error reduce pannudhaa nu. Ithellaam use panni, rules grow pannuvomaa, prune pannuvomaa decide pannrom."

---

## 6. `source_self_organization()` — Grow & Prune Source Rules

**Enna panrom?**  
Source FNN rules-a automatically adjust pannrom — unnecessary rules remove, useful rules add.

### Grow (Eq. 13–14):
- **Condition:** `M_l > M_avg` AND `C_l > C_avg` → Rule effective-a irukku  
- **Action:** Best rule-oda center near-la oru new rule add pannrom (small perturbation)  
- **Tanglish:** "Oru rule romba useful-a irukku, so adhu cover panna area increase pannanum" nu adichu oru new rule create pannrom.

### Prune (Eq. 15):
- **Condition:** `M_l < M_avg` AND `C_l < C_avg` → Rule ineffective  
- **Action:** Lowest (M + C) irukka rule-a delete pannrom  
- **Tanglish:** "Oru rule neither fire aagudhu nor error reduce pannudhu → waste, remove pannirum."

**Viva Q: "Self-organization eppaddi work aagudhu?"**  
> "R, M, C indexes use panni effective rules identify pannrom. Effective rule irundhal additional rule add pannrom (grow). Ineffective rule irundhal remove pannrom (prune). Idhu automatic-a network structure optimize aagudhu."

---

## 7. `KnowledgeExtractor.extract_rules()` — Domain Knowledge Extraction

**Enna panrom?**  
Expert domain knowledge-a fuzzy rules-a convert pannrom.

**Steps:**  
1. **Feature profiling:** Each feature-oda mean, std, quartiles calculate pannrom  
2. **Correlation analysis:** AT, V, AP, RH — PE-oda correlation kaanpom  
   - AT ↑ → PE ↓ (negative), V ↑ → PE ↓, AP ↑ → PE ↑ (slightly), RH ↑ → PE ↓  
3. **Linguistic levels:** Low / Medium / High — 3 levels per feature  
   - Low center = Q25, Medium = Q50 (median), High = Q75  
4. **K-Means rules:** Data clusters-a based-a additional rules generate pannrom  

**Output:** Knowledge-tagged fuzzy rules (`source='knowledge'`)

**Viva Q: "Knowledge extraction eppaddi panneenga?"**  
> "Domain expertise-a use panni, AT high irundhal PE low aagum nu theriyum. Idha linguistic levels-a (Low/Medium/High) encode pannrom. Q25, Q50, Q75-a center-a use panni Gaussian MF rules create pannrom. Plus K-Means clustering-um use pannrom."

---

## 8. `DKSOFNN.forward()` — Cooperative Gating

**Enna panrom?**  
Knowledge rules + Data rules + Compensation rules — Ippaddi 3 branches combine pannrom.

**Formula:**
```
y = α · y_Knowledge + (1 − α) · y_Data + y_Compensation
```

**Alpha (α) eppaddi decide pannrom?**
```
α = sigmoid( gate_weight × (conf_K − conf_D) + gate_bias )
```
- `conf_K` = Knowledge rules-oda average firing strength  
- `conf_D` = Data rules-oda average firing strength  
- Knowledge rules more confident → α → 1 → knowledge dominate  
- Data rules more confident → α → 0 → data dominate  

**Tanglish:** "Automatic-a decide pannrom — knowledge nambagam-a irundhal knowledge use pannrom, illena data use pannrom. Compensation rules both fail aagum podhu bridge pannrom."

**Viva Q: "Cooperative gating enna?"**  
> "Knowledge branch-um data branch-um separately predict pannrom. Confidence compare panni, oru adaptive gate α compute pannrom. Alpha based-a weighted average eduthu final output kudupom. Idhu dynamic-a adapt aagudhu."

---

## 9. `rule_growing()` — Data-Driven Rule Growing

**Enna panrom?**  
New data region cover panna new rules add pannrom.

**Condition (2 must be true):**
1. `|error| > ε_add` (0.05) — Prediction error too high  
2. `max firing strength < h_min` (0.10) — No existing rule covers this sample  

**Action:**  
High-error sample-oda features-a center-a use panni new `'data'` rule create pannrom.

**Tanglish:** "Oru sample-ku error romba aachu, plus edhuvum cover pannala. So new rule add pannrom, adha handle panna."

---

## 10. `structural_compensation()` — Compensation Rule

**Enna panrom?**  
Knowledge rules AND Data rules — rendu-um fail aagum podhu, oru compensation rule create pannrom.

**Difference from rule_growing:**  
- rule_growing: Just data branch fail  
- compensation: BOTH branches fail — wider rule create pannrom (gap patch pannrom)  

**Tanglish:** "Knowledge-um theriyala, data-um cover pannala — rendu fail — adhanala wider, patch type rule create pannrom."

---

## 11. `rule_pruning()` — Rule Pruning

**Enna panrom?**  
Low-activation rules remove pannrom.

**Conditions to prune:**  
- `activation_count < prune_activation_thresh` (0.01) — Rule rarely fires  
- `age >= prune_age_threshold` (10 epochs) — Rule is mature (not newly created)  
- `n_rules > min_rules` (2) — Minimum rules maintain pannrom  

**Tanglish:** "Oru rule almost eppodum fire aagala, mature-um aachi — waste nu remove pannrom. But minimum 2 rules maintain pannrom."

---

## 12. `rule_merging()` — Rule Merging

**Enna panrom?**  
Two similar (overlapping) rules-a oru rule-a merge pannrom.

**Similarity formula:**
```
S(a, b) = exp( −0.5 × Σ (c_a − c_b)² / (σ_a² + σ_b²) )
```
- S > 0.85 → rules too similar → merge  
- Merged rule = more active rule-oda params keep pannrom  

**Tanglish:** "Rendu rules almost same area cover pannudhu — redundant. So merge pannrom, network simpler aagudhu."

---

## 13. `generate_adversarial_samples()` — Adversarial Training

**Enna panrom?**  
FGSM (Fast Gradient Sign Method) use panni adversarial samples generate pannrom — robustness improve pannrom.

**Formula:**
```
x_adv = x + ε × sign(∂Loss/∂x)
```
- `ε = 0.02` — small perturbation  
- Loss gradient direction-la input perturb pannrom  
- Adha train pannrom → model noise-ku robust aagudhu  

**Total Loss:**
```
Total Loss = Clean Loss + λ_adv × Adversarial Loss
```
`λ_adv = 0.3`

**Tanglish:** "Input-a slightly modify pannrom (noise add) — adversarial sample. Idha also train panna, real world noise-la model well perform pannudhu."

---

## 14. `update_consequent_params_lse()` — Least Squares Estimation

**Enna panrom?**  
Consequent weights (output layer weights) Regularized LSE use panni analytically solve pannrom.

**Formula:**
```
θ = (ΦᵀΦ + λI)⁻¹ Φᵀ y
```
- Φ = Normalized firing strength matrix  
- λ = regularization (overfitting avoid pannrom)  
- Closed-form solution → gradient descent faster converge aagudhu  

**Tanglish:** "Output weights-a gradient descent use pannama, direct matrix inversion use panni optimal solution edukkom. Idu Phase 1. Phase 2-la gradient use pannrom antecedent (centers, widths) update pannrom."

---

## 15. `train_dk_sofnn()` — Full Training Loop

**Enna panrom?**  
Complete DK-SOFNN training — 3 phases per epoch:

### Phase 1 — LSE Update
```
Consequent weights update using Least Squares (see #14)
```

### Phase 2 — Adversarial Incremental Learning
```
Antecedent params (centers, widths) + gate params update using Adam optimizer
Clean loss + Adversarial loss both use pannrom
```

### Phase 3 — Self-Organization (every 5 epochs)
```
rule_growing() → rule_pruning() → rule_merging() → structural_compensation()
```

**Hyperparameters:**
- `n_epochs = 150`  
- `batch_size = 512`  
- `lr = 0.005`  
- `self_org_interval = 5`  

**Tanglish:** "Oru epoch-la 3 things: LSE-la output weights fix pannrom, gradient-la antecedent update pannrom, 5 epoch-ku oru thadavai self-organization — grow, prune, merge pannrom."

---

## 16. `calculate_metrics()` — Evaluation

**3 Metrics:**

| Metric | Formula | Tanglish |
|--------|---------|---------|
| RMSE | √(mean((y_true − y_pred)²)) | Average error, MW units-la |
| sMAPE | mean(2·\|pred−true\| / (\|pred\|+\|true\|)) | Symmetric percentage error |
| MASE | mean(((pred−true)/true)²) | Scale-free squared relative error |

**Viva Q: "Metrics enna use panneenga?"**  
> "RMSE is Root Mean Squared Error — MW-la error eppaddi irukku nu. sMAPE is Symmetric Mean Absolute Percentage Error — percentage basis-la. MASE is Mean Absolute Scaled Error — scale independent. Three metrics use panna holistic evaluation kittum."

---

## 17. Target FNN Adjustment — Grow / Prune / Compensate / Keep

**4 Phases (Algorithm Steps 6–9):**

| Phase | Condition | Action | Equation |
|-------|-----------|--------|---------|
| Grow | R_T ≤ R_S AND M_T ≥ M_S AND C_T ≤ C_S | High-error sample center-la new rule add | Eq.(17-18) |
| Prune | (R_T ≥ R_S AND C_T ≥ C_S) OR (M_T ≤ M_S AND C_T ≥ C_S) | Lowest M_l rule remove | Eq.(19) |
| Compensate | (R_T ≥ R_S AND C_T ≤ C_S) OR (M_T ≤ M_S AND C_T ≤ C_S) | Worst target rule replace with source expert rule | Eq.(20-21) |
| Keep | None of above | Structure maintain pannrom | Eq.(22) |

**Viva Q: "Target FNN eppaddi adjust aagudhu?"**  
> "Source indexes R_S, M_S, C_S-oda target indexes R_T, M_T, C_T compare pannrom. Comparison result based-a 4 actions — grow, prune, compensate, keep. Compensate-la source expert rule-a target-la inject pannrom — idhu knowledge transfer."

---

## 18. Candidate Generation & Selection (Eqs. 29–30)

**Enna panrom?**  
Multiple candidate FNNs generate pannrom, best one select pannrom.

**Candidates:**  
- Candidate 1: After growing  
- Candidate 2: After pruning  
- Candidate 3: After compensating (source expert inject)  
- Candidate 4: Keep same  

**Score:**
```
Score = E_regularized + β × n_rules   (Eq. 29)
Best = argmin(Score)                   (Eq. 30)
```

**Tanglish:** "4 different structures try pannrom. Each-oda regularized error + rule count penalty calculate pannrom. Lowest score irukka structure select pannrom — accuracy + simplicity balance."

---

## 19. Data Preprocessing

**Steps:**
1. Excel file load (`Folds5x2_pp.xlsx`)
2. Features: AT, V, AP, RH | Target: PE
3. `MinMaxScaler` use panni [0, 1] normalize pannrom
4. Source data: first 1500 samples, Target train: 1500–1600 (100 samples), Target test: 1600–1900 (300 samples)
5. Target labels-la noise add pannrom (domain discrepancy simulate pannrom): `y += N(0, 0.05)`

**Viva Q: "Data eppaddi prepare panneenga?"**  
> "MinMaxScaler use panni all features 0 to 1 range-la normalize pannrom. Source data 1500 samples, target train 100 samples only — insufficient data scenario simulate pannrom. Target labels-la 5% Gaussian noise add panni domain discrepancy create pannrom."

---

## 20. Complete Algorithm Flow (Big Picture)

```
1. Load & Normalize data
2. Extract Knowledge Rules (KnowledgeExtractor)
3. Initialize DKSOFNN with knowledge rules
4. Source FNN train pannrom (300 epochs, SGD)
5. Source indexes calculate pannrom (R_S, M_S, C_S)
6. Source self-organization (grow/prune source rules)
7. Target training loop (N_T = 50 iterations):
   a. Target indexes calculate (R_T, M_T, C_T)
   b. Source vs Target compare
   c. Grow / Prune / Compensate / Keep
   d. Candidates generate & best select
   e. Target FNN parameter update (LSE + Gradient)
   f. Adversarial samples use pannrom
8. Final prediction on test set
9. Metrics calculate (RMSE, sMAPE, MASE)
10. Visualize: Prediction plot, Rule membership functions, Gate analysis
```

---

## 21. Key Technical Terms — Quick Reference

| Term | Tanglish |
|------|---------|
| Fuzzy Rule | IF condition-THEN output — approximate reasoning use pannrom |
| Gaussian MF | Bell-shaped curve, center 'c' and width 'σ' use pannrom |
| Firing Strength | Input oru rule-ku eppaddi match aagudhu nu |
| Self-Organization | Automatically rules add/remove pannrom — structure dynamic |
| Transfer Learning | Source domain knowledge → target domain apply pannrom |
| Knowledge Transfer | Source expert rule-a target FNN-la inject pannrom |
| Adversarial Training | Perturbed inputs train pannrom — robustness improve |
| Cooperative Gating | Knowledge + Data branches-a α use panni blend pannrom |
| LSE | Matrix inversion use panni optimal weights direct calculate |
| FGSM | Gradient sign direction-la input perturb pannrom |

---

## 22. Expected Viva Questions & Answers

**Q1: "Project enna pathi sollunga?"**  
> "Sir, DK-SOFNN implement pannrom. Oru power plant-oda electrical output predict pannrom. Insufficient target data problem-ku, source domain knowledge and data use panni transfer learning panni solve pannrom. Fuzzy neural network use pannrom — rules automatically grow and prune aagudhu."

**Q2: "Fuzzy rules enna advantage?"**  
> "Interpretable — rule read panni understand panlaam. 'IF Temperature is High THEN output is Low' — expert domain knowledge encode panlaam. Plus, neural network-oda learning capability-um combine aagudhu."

**Q3: "Self-organization enna?"**  
> "Network automatically structure determine pannrom. Fixed architecture vendam. R, M, C indexes based-a rules add (grow), remove (prune) pannrom. So, problem-ku fit aana size automatically decide aagudhu."

**Q4: "Transfer learning eppaddi use panneenga?"**  
> "Source domain 1500 samples-la train pannrom. Source rules-oda knowledge mine pannrom. Target domain 100 samples only irukku — insufficient. So source expert rule-a target FNN-la compensate phase-la inject pannrom. Idhu knowledge transfer."

**Q5: "Adversarial training ennakku use?"**  
> "Real world-la input data-la noise irukkum. FGSM use panni intentionally perturbed inputs train pannrom. So model noise-la-yum well predict pannudhu — robust aagudhu."

**Q6: "Results eppaddi irukku?"**  
> "DK-SOFNN, Linear Regression, SVR, Random Forest, MLP compare pannrom. RMSE, sMAPE, MASE metrics use pannrom. DK-SOFNN, insufficient target data irukumbodhum better accuracy achieve pannudhu — because source knowledge leverage pannrom."

**Q7: "Alpha (gate) enna role?"**  
> "α dynamically decide pannrom — knowledge branch-a nambuvomaa, data branch-a nambuvomaa nu. Knowledge rules confident irundhal α→1. Data rules better irundhal α→0. Automatic-a adapt aagudhu based on input."

**Q8: "Dataset enna?"**  
> "UCI Combined Cycle Power Plant dataset. 9568 rows. 4 features: AT (temperature), V (vacuum), AP (pressure), RH (humidity). Target: PE (net hourly electrical energy in MW). MinMaxScaler use panni normalize pannrom."

---

*All the best for your viva! Neenga confident-a explain pannuveengana sure-a mark varum!* 🎓
