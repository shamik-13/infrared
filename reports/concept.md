Understanding This Competition From First Principles

  1. What is NIR Spectroscopy? (The Physical Measurement)

  Imagine you shine a beam of light at a piece of wood. Not visible light — near-infrared light (wavelengths just beyond what your eyes can see). Different molecules inside the wood absorb different wavelengths of
   that light. What comes out the other side (or bounces back) tells you what's inside the wood.

  The instrument sweeps through many wavelengths and at each one measures how much light got absorbed. That measurement is called absorbance. The result is a spectrum — a curve of absorbance vs. wavelength.

  2. What Your Data Actually Looks Like

  Each row is one wood sample. The 1,555 numeric columns are absorbance readings at evenly-spaced wavelengths:

  Wavenumber range: 9993.8 → 3999.8 cm⁻¹  (1,555 points, spaced ~3.86 cm⁻¹ apart)
  Absorbance values: roughly -0.55 to 2.01

  Wavenumber (cm⁻¹) is just the inverse of wavelength. Higher wavenumber = shorter wavelength. It's the standard x-axis unit in spectroscopy. Think of it like "frequency of the light."

  So each row is essentially a 1,555-dimensional vector — a fingerprint of how that piece of wood interacts with infrared light.

  3. Why Water Shows Up in the Spectrum

  Water molecules (H₂O) have characteristic vibrations that absorb NIR light at specific wavenumbers. The data confirms this powerfully:

  Dry vs. Wet Cypress (same species, same wood type):

  ┌────────────┬───────────────────┬─────────────────────┬────────────┐
  │ Wavenumber │ Dry (1% moisture) │ Wet (199% moisture) │ Difference │
  ├────────────┼───────────────────┼─────────────────────┼────────────┤
  │ ~7000 cm⁻¹ │ 0.009             │ 0.971               │ +0.945     │
  ├────────────┼───────────────────┼─────────────────────┼────────────┤
  │ ~5200 cm⁻¹ │ 0.133             │ 1.376               │ +1.243     │
  ├────────────┼───────────────────┼─────────────────────┼────────────┤
  │ ~5000 cm⁻¹ │ 0.072             │ 1.253               │ +1.181     │
  └────────────┴───────────────────┴─────────────────────┴────────────┘

  The wet wood absorbs massively more light at these wavenumbers. That's because ~5200 cm⁻¹ and ~7000 cm⁻¹ are known water absorption bands — the exact wavelengths where water molecules vibrate and soak up
  infrared energy.

  4. Why This is Not a Simple Problem

  The multicollinearity problem: Neighboring spectral points are correlated at r = 0.9995 to 1.0000. This means the 1,555 features are NOT 1,555 independent pieces of information. Wavenumber 5200 and wavenumber
  5204 carry almost identical information. Standard regression (OLS) will completely break down because the feature matrix is nearly singular. You can't just throw this into LinearRegression().

  The species generalization problem: The variance decomposition shows that at the most moisture-correlated wavenumber (~7618 cm⁻¹), 91.5% of the variance is within-species and only 8.5% is between-species. This
  is actually good news — it means moisture dominates species effects at the key water bands. But your model still needs to handle the spectral baseline shifts that different wood types create.

  5. The Key Techniques — Explained for ML Engineers

  PLS Regression (Partial Least Squares)

  Think of it as supervised PCA followed by regression, done simultaneously.

  - PCA finds directions of maximum variance in X
  - PLS finds directions of maximum covariance between X and y

  With 1,555 features that are ~99.95% correlated with their neighbors, you need dimensionality reduction. But PCA doesn't know about your target. PLS does.

  PCA:  "What directions capture the most spread in the spectra?"
  PLS:  "What directions in the spectra are most predictive of moisture?"

  PLS extracts n_components (typically 5-20) latent variables that are linear combinations of your 1,555 features, chosen to maximize their correlation with moisture. Then it regresses on those. It's the standard
  algorithm in chemometrics (the field of doing chemistry with statistical models).

  In sklearn: from sklearn.cross_decomposition import PLSRegression

  Spectral Preprocessing (Why It Matters for Generalization)

  This is where the species-generalization problem gets solved. Different wood species have different physical structures (density, grain, surface texture). This causes two artifacts in the spectra that have
  nothing to do with moisture:

  Problem 1 — Baseline shift (additive effect):
  One species' spectrum might be shifted up or down overall. Like if someone added a constant to every measurement. This is caused by light scattering differences.

  Solution — SNV (Standard Normal Variate):
  For each sample's spectrum independently: subtract the mean, divide by the standard deviation. This normalizes each spectrum to zero-mean unit-variance. It kills baseline offsets.

  # SNV is just z-scoring each ROW (not column!)
  def snv(spectra):
      mean = spectra.mean(axis=1, keepdims=True)
      std = spectra.std(axis=1, keepdims=True)
      return (spectra - mean) / std

  Problem 2 — Multiplicative scatter (scaling effect):
  One species might have all its absorbance values scaled by some factor (e.g., denser wood absorbs more light overall). This is a multiplicative effect, not additive.

  Solution — MSC (Multiplicative Scatter Correction):
  Regress each spectrum against the mean spectrum, then correct for the slope and intercept. Removes both additive and multiplicative effects.

  Problem 3 — Overlapping peaks:
  Different chemical components (cellulose, lignin, water) have absorption peaks that overlap. The raw spectrum is a sum of broad, overlapping humps.

  Solution — Savitzky-Golay derivatives:
  Take the 1st or 2nd derivative of the spectrum. Derivatives sharpen peaks and remove baselines:
  - 1st derivative removes constant baseline offsets (the additive problem)
  - 2nd derivative removes both constant and linear baseline trends, and sharpens peaks

  from scipy.signal import savgol_filter
  # window_length=11, polynomial_order=2, deriv=1 for 1st derivative
  spectra_d1 = savgol_filter(spectra, window_length=11, polyorder=2, deriv=1, axis=1)

  Why these matter for this competition specifically: Since train and test species are completely different, your model will see spectra from wood it's never encountered. These preprocessing steps strip away
  species-specific artifacts and leave behind the moisture signal, which is universal (water is water, regardless of what wood it's in).

  Other Approaches That Apply

  Ridge / Lasso / ElasticNet regression: Handle the multicollinearity problem through regularization instead of dimensionality reduction. Especially Lasso, which will select a sparse set of the most predictive
  wavenumbers.

  Gradient Boosting (XGBoost/LightGBM): Can work on the raw or preprocessed spectra. Tree-based models handle correlated features naturally (they just pick one of the correlated features). But with 1,555 features
  and 1,322 samples, overfitting is a risk.

  CNNs (1D Convolutional Neural Networks): Treat each spectrum as a 1D signal. Conv layers naturally learn local spectral patterns (like absorption peaks). With proper preprocessing this can work, but the dataset
  is small (1,322 samples).

  6. Recommended Pipeline

  Raw spectra (1555 features)
      → Spectral preprocessing (SNV or SG derivative)  -- removes species artifacts
      → Dimensionality reduction (PLS or PCA)           -- handles multicollinearity
      → Regression (PLS built-in, or feed components to Ridge/XGBoost)
      → Predict moisture content

  The simplest strong baseline would be: SG 1st derivative → PLS regression with 10-15 components, cross-validated. This is the textbook chemometrics approach and it directly addresses both the multicollinearity
  problem and the species-generalization problem.