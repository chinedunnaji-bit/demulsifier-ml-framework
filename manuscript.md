# A Machine-Learning Framework for Structure-Based Demulsifier Selection: Reducing Bottle Testing in Crude Oil Emulsion Treatment

**Chinedu George Nnaji**
University of Texas at Dallas, Richardson, TX, USA
nnajichinedugeorge@gmail.com


## Abstract

Selecting a demulsifier for a given crude oil emulsion is still largely an empirical exercise. Operators run bottle tests across many candidate chemicals and dosages, then pick what works, often with a safety margin of excess dosing. The process is repeated for each new fluid because demulsifier performance depends on the specific chemistry of both the oil and the additive. This paper sets out a machine learning framework that treats demulsifier selection as a molecular property prediction problem. The central idea, drawn from earlier work showing that a waste derived natural extract could break a crude oil emulsion with efficiency comparable to synthetic products (Okoro et al., 2020), is that demulsification efficiency is a function of measurable molecular and fluid properties, and that a model can learn this function from data. I describe how to represent demulsifiers and crude oils as numerical features, which model families suit the small and uneven datasets typical of this domain, and how an active learning loop can cut the number of physical tests needed by choosing the most informative experiments first. I also give a validation protocol that reflects how the model would be used in practice, and I discuss the main obstacles, including data scarcity, distribution shift between oils, and the risk of models that fit the laboratory but fail in the field. As a proof of concept, I apply the pipeline to three public datasets spanning an order of magnitude in size: the critical micelle concentration of 202 surfactants, a closely related amphiphile property, and the standard ESOL (1,128) and Lipophilicity (4,200) molecular benchmarks. A Gaussian process reaches R2 = 0.79 on the surfactant set and 0.89 on ESOL under random cross validation, matching or beating the published baselines for these benchmarks; its predictive uncertainty is well calibrated; and an ablation shows that compact physico-chemical descriptors outperform high-dimensional fingerprints in the small-data regime while fingerprints overtake them only on the largest set. On every dataset, performance falls under a scaffold based split that holds out whole chemical families, quantifying the generalization gap to unseen chemistries, largest where data are scarcest. An active learning loop finds a top performing surfactant in about 25 percent fewer experiments than random selection. Demulsification outcome data are not publicly available at scale, so this serves as a methodological demonstration rather than a demulsification result, a distinction I keep explicit throughout. The aim is a practical path from bottle testing toward guided prediction, not a claim that prediction replaces measurement.

**Keywords:** demulsification, crude oil emulsions, machine learning, molecular descriptors, active learning, oilfield chemistry

---

## 1. Introduction

Produced crude oil arrives at the surface mixed with water. The two phases form a water in oil emulsion that is stabilized by natural surface active components in the oil, mainly asphaltenes and resins, which collect at the water droplet interface and resist coalescence (Kilpatrick, 2012; Sjöblom et al., 2003). Before the oil can be transported and refined, the water has to be removed, and this is usually done by adding a demulsifier. A demulsifier is a surface active chemical that reaches the interface, displaces or disrupts the stabilizing film, and lets the water droplets merge and settle.

The difficulty is that there is no single demulsifier that works everywhere. The right choice depends on the composition of the specific crude, its asphaltene and resin content, the water cut, the temperature, and the chemistry of the demulsifier itself. Because the relationship between these factors and the outcome is not captured by a simple rule, the field relies on the bottle test: mix a set of candidate chemicals with samples of the emulsion at several dosages, let them stand, and read off how much water separates. The procedure is reliable but slow, consumes chemicals and operator time, and has to be redone whenever the fluid changes. Conservative overdosing, used to stay on the safe side of performance, adds cost and pushes more chemical into the produced water stream.

This pattern, expert trial and error standing in for a predictive model, is common across chemical selection in energy production, and it is exactly the kind of problem that data driven methods have started to solve in neighboring fields. The clearest example is protein structure prediction. For decades the three dimensional shape of a protein could only be found by experiment. A learned model then showed that the mapping from sequence to structure could be predicted directly with high accuracy (Jumper et al., 2021). The lesson is general: when a property is determined by molecular structure, and enough examples exist, the structure to property mapping can often be learned rather than measured one case at a time.

Demulsification fits that description. The result reported in (Okoro et al., 2020), where a waste derived rice bran extract achieved a demulsification efficiency of 85.6 percent under stated conditions and performed close to synthetic demulsifiers, was useful not only as a green chemistry finding but because of how it was reached. The work tied performance to the molecular makeup of the extract identified through GC-MS, which reframes demulsification as a question of molecular compatibility between the additive and the oil rather than a question of additive strength alone. If performance is a function of molecular properties, then it is a function a model can approximate.

This paper describes how to build that model and, just as importantly, how to use it without overstating what it can do. The contribution is a framework: a representation of the inputs, a choice of model families suited to the data we actually have, an active learning procedure that reduces the number of bottle tests, and a validation protocol honest about field deployment. I do not present this as a finished, validated system. Empirical validation on a curated dataset is the next step, and the paper states clearly where that evidence belongs.

## 2. Problem statement

Let an instance be a pairing of a crude oil emulsion with a demulsifier applied at a given dosage and condition. For each instance we want to predict a performance target, most often demulsification efficiency, the fraction of water separated within a fixed time, though water drop rate or residual water content can serve the same role.

The inputs split into three groups:

1. **Demulsifier properties.** For a defined chemical these include molecular weight, the hydrophilic to lipophilic balance, the ratio of ethylene oxide to propylene oxide units in polymeric demulsifiers, branching, and a calculated partition coefficient. For a natural or poorly defined extract, a compositional profile from GC-MS or similar analysis stands in for a single structure.
2. **Crude and emulsion properties.** Asphaltene and resin content, the SARA fractions, acid number, density or API gravity, viscosity, water cut, and salinity.
3. **Process conditions.** Temperature, settling time, dosage, and mixing.

The target is the measured performance. The modeling task is to learn a function from these inputs to the target that generalizes to oils and demulsifiers not seen during training. The practical test is not curve fitting on a fixed table. It is whether, given a new crude, the model can rank candidate demulsifiers well enough to shrink the bottle test program to a short confirmatory set.

## 3. Representing demulsifiers and crudes as features

A model needs numbers, so the chemistry has to be encoded.

**Defined chemicals.** Where the demulsifier is a known compound or formulation, standard cheminformatics tooling converts a structure into descriptors. Options include circular fingerprints such as Morgan or ECFP, physico chemical descriptors computed by libraries like RDKit, and graph representations that keep the atoms and bonds explicit for graph neural networks. Each option trades interpretability against flexibility. Descriptor vectors are easy to inspect and work with small data. Learned graph representations can capture structure more fully but need more examples to pay off.

**Extracts and mixtures.** Many effective demulsifiers, including the bio derived materials of interest here, are not single molecules. For these, the input is a composition vector, for example the relative abundance of fatty acid chains and other components from a GC-MS profile, optionally summarized by weighted averages of per component descriptors. This is the representation that connects directly to the 2020 work, where the active extract was characterized by its molecular profile rather than a single formula.

**Crude side features.** SARA fractions, asphaltene content, and the bulk properties listed in Section 2 form the oil descriptor. Where spectra are available, for example FTIR or NMR summaries, they can be reduced to a small number of features and added.

The two sides are then combined into one input per instance. Concatenation is the simple baseline. Interaction terms, or a model that takes the two descriptor sets and learns their interaction, can express the compatibility idea more directly, since performance is expected to depend on the match between additive and oil rather than on either alone.

## 4. Model families suited to small, uneven data

Oilfield chemistry datasets are small by machine learning standards, often tens to low hundreds of measured instances, gathered under varying protocols and skewed toward chemicals that already work. The choice of model has to respect that.

**Tree ensembles.** Random forests and gradient boosted trees are a sensible first choice. They handle mixed feature types, tolerate modest dataset sizes, need little tuning, and give feature importance estimates that help check whether the model is using chemically reasonable signals.

**Gaussian process regression.** A Gaussian process is attractive here for two reasons. It performs well with few examples, and it returns a calibrated uncertainty with each prediction. That uncertainty is what makes guided experiment selection possible, as Section 5 describes. The cost is sensitivity to the choice of kernel and poor scaling to very large datasets, neither of which is limiting at the data sizes seen in this field.

**Graph neural networks.** For defined chemicals with enough data, models that operate on the molecular graph can outperform fixed descriptors. In the small data regime they usually need help, either pretraining on large public molecular datasets and fine tuning on the demulsification data, or use as a feature extractor feeding a simpler model. They are listed here as an option to grow into, not a default.

**Transfer and multi task learning.** Because labeled demulsification data are scarce, borrowing strength from related data helps. A model pretrained on large molecular property datasets carries general structure to property knowledge that can be adapted. Treating related targets, such as water drop rate and residual water, as joint tasks can also improve a model over training each in isolation.

A reasonable program starts with a tree ensemble baseline for accuracy and feature checks, adds a Gaussian process for the uncertainty needed by active learning, and considers graph models only once the dataset and the gains justify them.

## 5. Active learning to reduce bottle testing

The point of the framework is fewer physical tests, not a model for its own sake. Active learning provides the mechanism. Instead of testing candidates at random or by habit, the model proposes which experiment to run next based on what would teach it the most.

The loop is straightforward. Start with a small set of measured instances. Train the model, including its uncertainty estimate. For the pool of untested candidate chemicals and dosages on the current oil, score each one by an acquisition rule. Two rules cover most needs: pick the candidate the model predicts will perform best, when the goal is to find a working demulsifier quickly, or pick the candidate where the model is most uncertain, when the goal is to improve the model (Settles, 2009). A balance of the two, expected improvement, is a common default (Jones et al., 1998). Run the chosen bottle test, add the result to the training set, and repeat until a candidate meets the performance target or the budget is spent.

Used this way, the model does not remove the bottle test. It orders it. The expected benefit is that a short, model guided sequence reaches an acceptable demulsifier with fewer trials than an unguided sweep. The size of that benefit is an empirical question. In the proof of concept of Section 7, an uncertainty guided loop found a top performing candidate in a median of nine queries against twelve for random selection, a reduction of about 25 percent on that dataset. Whether the same holds on demulsification data is exactly the kind of claim this framework is meant to be tested against.

## 6. Validation protocol

How a model is evaluated decides whether the numbers mean anything. Random splits of a combined table overstate performance here, because instances from the same oil leak between training and test and the model is rewarded for memorizing fluids rather than generalizing to new ones.

The protocol should match deployment:

- **Leave one oil out.** Hold out all instances from a given crude, train on the rest, and test on the held out oil. This measures the case that matters, performance on a fluid the model has not seen.
- **Ranking metrics, not only error.** Since the practical use is to rank candidate demulsifiers for a new oil, report rank correlation and top k hit rate alongside regression error. A model that ranks well can be useful even if its absolute predictions are loose.
- **Honest baselines.** Compare against the choices a practitioner would make without a model, for example always selecting the demulsifier class that worked most often, so any claimed gain is over current practice rather than over a straw man.
- **Uncertainty calibration.** If the model drives active learning, check that its stated uncertainty matches observed error, since the experiment selection is only as good as the uncertainty behind it.

Section 7 applies this thinking to public proxy datasets. Because those datasets are sets of single molecules rather than oil and additive pairings, the leave one oil out idea is realized there as a scaffold based split that holds out whole chemical families, which is the same test of generalization to unseen chemistry.

## 7. Proof-of-concept results on public molecular datasets

Demulsification-outcome datasets are proprietary and not available at the scale needed to train and honestly test the models above. To demonstrate that the pipeline behaves as claimed, I applied it to public datasets for closely related, structure-governed molecular properties, and I report results not on one dataset but on three of increasing size. The primary, on-topic dataset is the critical micelle concentration (CMC) of surfactants: surfactants and demulsifiers are both amphiphiles whose behavior is governed by molecular structure and interfacial activity, and CMC, like demulsification efficiency, is an interfacial property learnable from molecular features. To show that the method is not tuned to one small dataset, I additionally ran the identical pipeline on two standard cheminformatics benchmarks: aqueous solubility (ESOL) and octanol-water distribution (Lipophilicity). These are methodological proxies, not demulsification results, and I treat them as such throughout.

**Data and setup.** Three public datasets were used, each a set of SMILES structures with a measured scalar target, downloaded from its canonical source: (i) CMC-202, 202 surfactants with measured log-CMC (Qin et al., 2021); (ii) ESOL, 1,128 compounds with measured aqueous solubility in log mol/L (Delaney, 2004; Wu et al., 2018); (iii) Lipophilicity, 4,200 compounds with measured octanol-water logD at pH 7.4 (Wu et al., 2018). Molecules were featurized two ways: fifteen physico-chemical descriptors computed with RDKit (Landrum et al.), and 2048-bit Morgan fingerprints (Rogers and Hahn, 2010). Models were a ridge-regression baseline, a random forest, gradient boosting, and a Gaussian process with an RBF kernel (Rasmussen and Williams, 2006). Code and data are provided for reproducibility; the entire multi-dataset study is one fixed-seed script.

**Prediction accuracy (random 5-fold cross-validation).** A standard, data-efficient model recovers each structure-to-property relationship, and accuracy tracks how learnable the property is from bulk descriptors. On CMC the Gaussian process was best (R2 = 0.79, RMSE = 0.53 log units, Spearman rank correlation 0.87), clearly ahead of the ridge baseline (R2 = 0.67). On ESOL the random forest and Gaussian process reached R2 = 0.89 (RMSE ≈ 0.69, Spearman 0.94). Lipophilicity was hardest, R2 ≈ 0.49 for the best models (RMSE ≈ 0.85, Spearman 0.71), which is expected because octanol-water partitioning depends on ionization and conformational effects that two-dimensional descriptors capture only partly; the same difficulty appears in the published literature for this benchmark. Figure 1 plots predicted against measured values (out-of-fold) for the Gaussian process on all three datasets.

| Dataset (n) | Best model | R2 | RMSE | Spearman | Ridge R2 |
|---|---|---|---|---|---|
| CMC-202 (202) | Gaussian process | 0.79 | 0.53 | 0.87 | 0.67 |
| ESOL (1,128) | RF / Gaussian process | 0.89 | 0.69 | 0.94 | 0.79 |
| Lipophilicity (4,200) | RF / Gaussian process | 0.49 | 0.85 | 0.71 | 0.26 |

**Comparison to published baselines.** Because ESOL and Lipophilicity are standard benchmarks, the numbers can be checked against the literature. On ESOL the compact 15-descriptor models here (RMSE ≈ 0.69) match or beat the MoleculeNet random-forest and graph-convolution baselines (test RMSE ≈ 1.07 and ≈ 0.97 respectively) (Wu et al., 2018), though they do not reach the best deep message-passing networks (≈ 0.58). On Lipophilicity the best configuration here, descriptors and fingerprints combined (RMSE ≈ 0.69), beats the MoleculeNet random forest (≈ 0.88) and is competitive with graph convolution (≈ 0.66) (Wu et al., 2018). Protocols differ slightly (5-fold cross-validation here versus a single random test split in MoleculeNet), so these are order-of-magnitude checks rather than head-to-head claims; the point is that a deliberately simple, reproducible pipeline lands in the same range as established methods.

**Generalization to unseen chemistries (scaffold split).** The more informative test holds out whole molecular scaffolds, so test molecules share no core structure with training, the direct analogue of a new crude or a new demulsifier family. Under this split every dataset degraded, and the size of the gap is itself the finding. On CMC, the smallest set, generalization collapsed: the best model fell to R2 = 0.36 and the Gaussian process to near zero (≈ 0.04). On ESOL the gap was moderate (best R2 = 0.79, Gaussian process 0.56). On Lipophilicity the best model held R2 = 0.35 against a random-split ceiling of 0.49. The pattern is consistent and important: the random-versus-scaffold gap is real on every dataset and is largest where data are scarcest. Reporting only the random-split number would overstate real-world performance, exactly the caution the protocol of Section 6 is built to enforce, and the reason model uncertainty must be used to flag out-of-distribution inputs.

**Uncertainty calibration.** Because the active-learning loop of Section 5 is driven by the model's stated uncertainty, that uncertainty must be trustworthy. Using out-of-fold Gaussian-process predictions, I compared the observed coverage of the model's credible intervals against their nominal level (Figure 3). On all three datasets the intervals are close to nominal and mildly conservative, with one-sigma coverage 0.72-0.73 against an ideal 0.68 and two-sigma coverage 0.94 against an ideal 0.95, and an expected calibration error of 0.03-0.06. Well-calibrated uncertainty is what licenses using the Gaussian process both to choose the next experiment and to flag when a new input sits outside the model's experience.

**Feature ablation.** Which representation wins depends on how much data there is (Figure 4). On the two smaller sets the fifteen interpretable descriptors clearly beat 2048-bit Morgan fingerprints (CMC R2 0.60 vs 0.40; ESOL 0.89 vs 0.68), consistent with high-dimensional fingerprints needing more examples than are available. On the largest set that reverses: fingerprints edge ahead (Lipophilicity R2 0.53 vs 0.50) and combining descriptors with fingerprints is clearly best (0.67). This is direct, data-driven evidence for the representation reasoning in Section 3: in the small-data regime that demulsification occupies, compact physically meaningful descriptors are the right default, and a descriptor-count sweep shows roughly ten descriptors already capture most of the signal on every dataset.

**Active learning (retrospective simulation).** Treating the labeled CMC dataset as an oracle, I simulated the loop of Section 5: starting from eight random measurements, the model repeatedly requested the next label until it found a surfactant in the best-performing 5 percent (lowest CMC). Averaged over twenty-five random seeds, an uncertainty-guided strategy reached a top performer in a median of nine queries against twelve for random selection, a reduction of about 25 percent; a greedy exploit strategy was similar (Figure 2). The saving is modest and dataset-specific and should not be extrapolated to demulsification without direct measurement, but it demonstrates the mechanism on real data, and the calibration result above is what makes that guidance credible: guiding which experiment to run next reduces how many are needed.

**Why no cross-dataset surfactant test.** A stronger check would train on one surfactant CMC dataset and test on a fully independent one. I searched for such a set and did not find one that is honestly usable: the openly available surfactant CMC collections overlap heavily in their source molecules, one candidate "test set" of 65 surfactants shared 27 molecules (about 42 percent) with the dataset already used here, most of them at identical measured values, so a cross-dataset number would reflect memorized overlap rather than generalization. Rather than report a leakage-inflated result, I rely on the scaffold split, which holds out whole chemical families within each dataset, as the honest generalization test, and I flag the absence of an independent surfactant benchmark as a real limitation.

**What this does and does not show.** It shows that the featurization, models, evaluation, and active-learning loop proposed here work across three real molecular-property datasets spanning an order of magnitude in size, that the models are competitive with published baselines, that their uncertainty is calibrated, and, most importantly, it quantifies the generalization gap that any honest deployment must confront and shows that gap shrinking as data grow. It does not show a demulsification result, and it is not a substitute for the demulsification study set out in Section 9. It demonstrates that the method is sound and that its main risk, poor generalization to new chemistry, is real, measurable, and mitigated by more data and by honest uncertainty.

## 8. Limitations and risks

A framework paper owes the reader a clear account of where this can fail.

Data scarcity is the first constraint. Public demulsification datasets are limited, and proprietary ones are held by operators and service companies. Without enough varied data, any model will generalize poorly, and no method choice rescues that.

Distribution shift is the second. A model trained on a set of crudes can mislead on an oil chemically unlike anything in training. The leave one oil out protocol exposes this, and the model's uncertainty should be used to flag when a new oil sits outside its experience, in which case the recommendation is to fall back to measurement.

Representation gaps are the third. Bulk descriptors may miss the interfacial behavior that actually governs film disruption. Features that better reflect interfacial activity would likely help and are an open direction.

Finally, the field is not the bottle. Laboratory demulsification under controlled settling does not fully capture pipeline shear, residence time, and mixed chemical programs. A model validated in the laboratory is a starting point for field trials, not a substitute for them. Claims should stay within the evidence.

## 9. Outlook

The path from this framework to a working tool is concrete. Assemble a dataset that pairs characterized crudes with demulsifiers and measured performance, drawing on published studies and, where possible, operator data shared under agreement. Build the descriptor pipeline of Section 3. Train the baseline and Gaussian process models of Section 4, evaluate them under the leave one oil out protocol of Section 6, and report the active learning saving of Section 5 as a measured number. Then test the surviving model on a small set of new oils in the laboratory before any field claim.

The broader case is simple. Chemical selection in energy production rests heavily on trial and error, the data to do better are starting to exist, and the methods to learn structure to property relationships are mature in adjacent fields. Bringing them to bear on demulsification, carefully and with honest validation, can lower cost and chemical use across an operation that touches essentially every barrel of produced crude. The first step is the evidence, and that is the work this framework is built to support.

## Acknowledgments

[Optional]

## References

Delaney, J.S. "ESOL: Estimating Aqueous Solubility Directly from Molecular Structure." *Journal of Chemical Information and Computer Sciences*, 44(3), 1000-1005, 2004. DOI: 10.1021/ci034243x.

Jones, D.R.; Schonlau, M.; Welch, W.J. "Efficient Global Optimization of Expensive Black-Box Functions." *Journal of Global Optimization*, 13(4), 455-492, 1998. DOI: 10.1023/A:1008306431147.

Jumper, J.; Evans, R.; Pritzel, A.; Green, T.; Figurnov, M.; Ronneberger, O.; Tunyasuvunakool, K.; Bates, R.; Žídek, A.; Potapenko, A.; Bridgland, A.; Meyer, C.; Kohl, S.A.A.; Ballard, A.J.; Cowie, A.; Romera-Paredes, B.; Nikolov, S.; Jain, R.; Adler, J.; Back, T.; Petersen, S.; Reiman, D.; Clancy, E.; Zielinski, M.; Steinegger, M.; Pacholska, M.; Berghammer, T.; Bodenstein, S.; Silver, D.; Vinyals, O.; Senior, A.W.; Kavukcuoglu, K.; Kohli, P.; Hassabis, D. "Highly accurate protein structure prediction with AlphaFold." *Nature*, 596(7873), 583-589, 2021. DOI: 10.1038/s41586-021-03819-2.

Kilpatrick, P.K. "Water-in-Crude Oil Emulsion Stabilization: Review and Unanswered Questions." *Energy & Fuels*, 26(7), 4017-4026, 2012. DOI: 10.1021/ef3003262.

Landrum, G. et al. "RDKit: Open-source cheminformatics." https://www.rdkit.org (accessed [DATE]). Zenodo concept DOI: 10.5281/zenodo.591637. [Substitute the DOI of the specific release used, this work used RDKit 2026.03.3.]

Okoro, E.E.; Nnaji, C.G.; Sanni, S.E.; Ahuekwe, E.F.; Igwilo, K.C. "Evaluation of a naturally derived waste brown oil extract for demulsification of crude oil emulsion." *Energy Exploration & Exploitation*, 38(4), 905-922, 2020. DOI: 10.1177/0144598720905080.

Qin, S.; Jin, T.; Van Lehn, R.C.; Zavala, V.M. "Predicting Critical Micelle Concentrations for Surfactants Using Graph Convolutional Neural Networks." *The Journal of Physical Chemistry B*, 125(37), 10610-10620, 2021. DOI: 10.1021/acs.jpcb.1c05264. Dataset (`dataset_202.csv`): https://github.com/zavalab/ML (CMC_GCN/data/).

Rasmussen, C.E.; Williams, C.K.I. *Gaussian Processes for Machine Learning.* MIT Press: Cambridge, MA, 2006. ISBN 978-0-262-18253-9. https://gaussianprocess.org/gpml/.

Rogers, D.; Hahn, M. "Extended-Connectivity Fingerprints." *Journal of Chemical Information and Modeling*, 50(5), 742-754, 2010. DOI: 10.1021/ci100050t.

Settles, B. *Active Learning Literature Survey.* Computer Sciences Technical Report 1648, University of Wisconsin-Madison, 2009. http://digital.library.wisc.edu/1793/60660.

Sjöblom, J.; Aske, N.; Auflem, I.H.; Brandal, Ø.; Havre, T.E.; Sæther, Ø.; Westvik, A.; Johnsen, E.E.; Kallevik, H. "Our current understanding of water-in-crude oil emulsions. Recent characterization techniques and high pressure performance." *Advances in Colloid and Interface Science*, 100-102, 399-473, 2003. DOI: 10.1016/S0001-8686(02)00066-0.

Wu, Z.; Ramsundar, B.; Feinberg, E.N.; Gomes, J.; Geniesse, C.; Pappu, A.S.; Leswing, K.; Pande, V. "MoleculeNet: A Benchmark for Molecular Machine Learning." *Chemical Science*, 9(2), 513-530, 2018. DOI: 10.1039/C7SC02664A.

---

## Figures

All figures are produced by `code/make_scale_figures.py` from the fixed-seed results in `results/scale_results.json`; every plotted value is a real computed result.

- **Figure 1** (`results/fig3_scaling_parity.png`). Gaussian-process out-of-fold predicted vs. measured values on all three datasets (CMC-202, ESOL, Lipophilicity), with R2, RMSE, and Spearman annotated. Shows accuracy holding as data scale.
- **Figure 2** (`results/fig2_active_learning.png`). Retrospective active-learning simulation on the CMC set: queries needed to reach a top-5% surfactant, uncertainty-guided and greedy-exploit strategies vs. random.
- **Figure 3** (`results/fig4_calibration.png`). Gaussian-process uncertainty calibration: observed vs. expected coverage of credible intervals for each dataset; the diagonal is perfect calibration. Expected calibration error 0.03-0.06.
- **Figure 4** (`results/fig5_ablation.png`). Feature-set ablation (descriptors vs. Morgan fingerprints vs. both) per dataset, and the Gaussian-process R2 versus number of descriptors.
