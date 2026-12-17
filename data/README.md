# Sample-level data

milk.csv is a UTF-8 table of 245 samples in their modelling order. The first 86 columns contain mean volatile compound concentrations (µg/kg) and the final seven contain mean sensory scores. The table contains no missing cells. Row IDs in the analysis start at zero and refer to data rows excluding the header. The original workbook lists sample numbers in the same order in the GC–MS and sensory means sheets. No independence of production batches is assumed.

dictionary.csv gives one-based column position, corrected field name, web CSV name, role, unit, scale, observed extrema and negative-value count. Eight corrupted lactone prefixes were restored from the GC–MS means sheet. All numerical values equal the existing browser CSV. The maximum absolute difference from the source workbook means is below 4 × 10⁻⁸. Two negative values (one each for 3-Hexanol and 3-Furanmethanol) and all zeros are retained as supplied. No detection-limit interpretation or imputation was applied.

Milky, Fatty, Cooked, Oxidized, Sweet and Fresh (grassy note) have a 0–5 scale. Fatty is a sensory attribute. The workbook states 0–9 for Preference, whereas the web interface allows 0–10. Confirm the original scoring form before citing the upper bound. No scores were rescaled in the analysis.

This release covers sample means. Individual panel responses, raw instrument files, batch metadata and the separate FOSS measurements are outside this deposit.
