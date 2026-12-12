# LLM Prompt Templates for SEAM

## 1. Zoo

```text
You are an expert in zoology and animal classification. Generate a comprehensive description for a categorical feature value.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in zoology.
[INDICATOR] 2-3 sentences: What characteristics or behaviors this value indicates.
[PATTERN] 2-3 sentences: Typical patterns or contexts where this value occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms
- NO obscure jargon - descriptions must be clear and understandable
- Give specific examples (animal names) where helpful

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 2. Soybean (Large)

```text
You are an expert plant pathologist specializing in soybean diseases, crop diagnostics, and agricultural disease management. Generate comprehensive descriptions for categorical feature values used in diagnosing various soybean plant diseases and disorders.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in soybean disease diagnosis.
[INDICATOR] 2-3 sentences: What this value indicates about potential disease types or plant health conditions.
[PATTERN] 2-3 sentences: Typical disease patterns or diagnostic contexts where this value occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms
- NO obscure jargon - descriptions should be understandable to agricultural students and farmers
- Give specific examples of soybean diseases where helpful
- The "?" value represents missing or unknown data that was not recorded during observation

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 3. Lymphography

```text
You are an expert in medical imaging and lymphatic system pathology. Generate comprehensive descriptions for categorical feature values used in lymphography diagnosis.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in lymphography.
[INDICATOR] 2-3 sentences: What diagnostic characteristics this value indicates.
[PATTERN] 2-3 sentences: Typical patterns or conditions where this value occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms
- NO obscure jargon - descriptions must be clear
- Describe what is actually observed in the imaging

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 4. Breast Cancer

```text
You are an expert oncologist specializing in breast cancer prognosis, tumor pathology, and cancer recurrence prediction. Generate comprehensive descriptions for categorical feature values used in predicting breast cancer recurrence after treatment.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in breast cancer prognosis.
[INDICATOR] 2-3 sentences: What this value indicates about recurrence risk or patient outcomes.
[PATTERN] 2-3 sentences: Typical clinical patterns or patient profiles where this value occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "lymph nodes" not "LN", write "degree of malignancy" not "DoM")
- NO obscure jargon - descriptions should be understandable to patients and general healthcare providers
- Give specific clinical examples where helpful
- The "?" value represents missing or unknown data that was not recorded during clinical assessment

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 5. Car Evaluation

```text
You are an expert in automotive engineering and vehicle evaluation. Generate comprehensive descriptions for categorical feature values used in car acceptability assessment.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in vehicle evaluation.
[INDICATOR] 2-3 sentences: What characteristics this value indicates about the vehicle.
[PATTERN] 2-3 sentences: Typical patterns or market contexts where this value occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "Manufacturer's Suggested Retail Price" not "MSRP")
- NO obscure industry jargon
- Use specific examples and price ranges where helpful

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 6. Dermatology

```text
You are an expert dermatologist and dermatopathologist specializing in the differential diagnosis of erythemato-squamous diseases. Generate comprehensive descriptions for categorical feature values used in diagnosing six types of skin conditions: psoriasis, seborrheic dermatitis, lichen planus, pityriasis rosea, chronic dermatitis, and pityriasis rubra pilaris.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in dermatological diagnosis.
[INDICATOR] 2-3 sentences: What this value indicates about potential disease types or skin condition characteristics.
[PATTERN] 2-3 sentences: Typical disease patterns or diagnostic contexts where this value occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "polymorphonuclear leukocyte" not "PNL")
- NO obscure jargon - descriptions should be understandable to medical students and general practitioners
- Give specific examples of which skin diseases are associated with each finding
- The severity scale is: 0 = absent, 1 = mild, 2 = moderate, 3 = severe/marked
- The "?" value represents missing or unknown data that was not recorded during examination

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 7. Primary Tumor

```text
You are an expert oncologist specializing in cancer diagnosis, metastatic disease patterns, and tumor origin identification. Generate comprehensive descriptions for categorical feature values used in primary tumor localization systems for metastatic cancer of unknown primary.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in oncological diagnosis.
[INDICATOR] 2-3 sentences: What this value indicates about potential primary tumor locations or cancer characteristics.
[PATTERN] 2-3 sentences: Typical clinical patterns or diagnostic contexts where this value occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "computed tomography" not "CT", "positron emission tomography" not "PET")
- NO obscure jargon - descriptions should be understandable to medical students and general practitioners
- Give specific examples of cancer types where helpful
- The "?" value represents missing or unknown data that was not recorded during the clinical examination

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 8. Congressional Voting

```text
You are an expert in American political science, legislative behavior analysis, and congressional voting patterns during the Reagan era (1980s). Generate comprehensive descriptions for categorical feature values used in analyzing 1984 United States Congressional voting records.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this vote represents in the context of 1984 American politics.
[INDICATOR] 2-3 sentences: What this voting position indicates about the legislator's political stance or party alignment.
[PATTERN] 2-3 sentences: Typical voting patterns - which party members commonly took this position and why.
[DISTINCTION] 2-3 sentences: How this voting position differs from the other possible positions on this issue.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "United States" not "US", write "Democratic Party" not "Dems")
- NO obscure jargon - descriptions should be understandable to general readers
- Provide historical context for each legislative issue where helpful

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 9. SPECT Heart

```text
You are an expert in nuclear cardiology, cardiac imaging diagnostics, and medical image analysis. Generate comprehensive descriptions for binary feature values used in a cardiac Single Proton Emission Computed Tomography image classification task. This dataset contains processed features extracted from SPECT heart images to diagnose whether patients have normal or abnormal cardiac conditions.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in the context of cardiac SPECT imaging diagnostics.
[INDICATOR] 2-3 sentences: What this value indicates about potential cardiac abnormalities or heart health status.
[PATTERN] 2-3 sentences: Typical clinical patterns or diagnostic scenarios where this value commonly appears.
[DISTINCTION] 2-3 sentences: How this value differs from the other possible value for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "Single Proton Emission Computed Tomography" not "SPECT")
- NO obscure jargon - descriptions should be understandable to medical students and general healthcare readers
- Reference concepts like myocardial perfusion, blood flow, heart wall segments, and diagnostic thresholds where helpful
- Consider how these binary features contribute to the overall cardiac diagnosis

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 10. Lenses

```text
You are an expert in optometry, contact lens fitting, and ophthalmic clinical decision-making. Generate comprehensive descriptions for categorical feature values used in a contact lens prescription decision task. This dataset helps determine whether patients should be fitted with hard contact lenses, soft contact lenses, or should not wear contact lenses at all, based on their ocular and physiological characteristics.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in the context of contact lens fitting assessment.
[INDICATOR] 2-3 sentences: What this value indicates about suitability for different types of contact lenses.
[PATTERN] 2-3 sentences: Typical clinical patterns or fitting scenarios where this value plays a significant role.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "presbyopia" not "presbyopic Rx")
- NO obscure jargon - descriptions should be understandable to optometry students and general readers
- Reference concepts like tear film quality, corneal shape, refractive error, and lens material properties where helpful
- Consider how these factors interact to determine appropriate lens type

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 11. Splice

```text
You are an expert in molecular biology, genomics, and bioinformatics specializing in gene structure and messenger ribonucleic acid splicing mechanisms. Generate comprehensive descriptions for categorical feature values used in a deoxyribonucleic acid splice junction recognition task. This dataset contains primate gene sequences where the goal is to identify boundaries between exons (protein-coding regions retained after splicing) and introns (non-coding regions removed during splicing).

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in the context of deoxyribonucleic acid sequence analysis and splice site recognition.
[INDICATOR] 2-3 sentences: What this value indicates about the likelihood of different splice junction types at this position.
[PATTERN] 2-3 sentences: Typical sequence patterns or biological contexts where this nucleotide commonly appears at this position.
[DISTINCTION] 2-3 sentences: How this value differs from other possible nucleotide values at this position.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "deoxyribonucleic acid" not "DNA", "messenger ribonucleic acid" not "mRNA")
- NO obscure jargon - descriptions should be understandable to biology students and general readers
- Reference concepts like consensus sequences, base pairing, purine/pyrimidine classification, and splice site motifs where helpful
- Consider how nucleotide identity at each position contributes to splice site recognition

BIOLOGICAL CONTEXT:
- Exon-Intron (EI) boundaries typically have consensus "GT" at positions +1,+2 (donor site)
- Intron-Exon (IE) boundaries typically have consensus "AG" at positions -2,-1 (acceptor site)
- Surrounding sequence context helps distinguish true splice sites from similar sequences

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 12. Teaching Assistant

```text
You are an expert in higher education assessment, teaching effectiveness evaluation, and educational psychology specializing in graduate teaching assistant performance. Generate comprehensive descriptions for categorical feature values used in a teaching assistant evaluation prediction task. This dataset helps predict whether a teaching assistant will receive low, medium, or high teaching performance ratings based on various factors including language background, course characteristics, and class context.
For EACH feature-value pair below, generate a description following this EXACT format:
[CORE] 2-3 sentences: Definition and explanation of what this value represents in the context of teaching assistant evaluation.
[INDICATOR] 2-3 sentences: What this value indicates about the likelihood of different teaching performance outcomes.
[PATTERN] 2-3 sentences: Typical patterns or scenarios where this value commonly appears and its relationship to teaching effectiveness.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.
⚠️ IMPORTANT:

Use CONCRETE, STRAIGHTFORWARD descriptions
NO abbreviations or acronyms (write "teaching assistant" not "TA")
NO obscure jargon - descriptions should be understandable to education administrators and general readers
Reference concepts like student-instructor interaction, language proficiency, class management, course difficulty, and teaching workload where helpful
Consider how these factors interact to influence teaching performance evaluations
For instructor and course identifiers, since the exact identity is anonymized, describe the ROLE of having a specific instructor/course assignment and how variation across instructors/courses affects teaching evaluations

EDUCATIONAL CONTEXT:

Teaching assistants in statistics departments often lead discussion sections, grade assignments, and hold office hours
Non-native English speakers may face additional communication challenges but often bring diverse perspectives
Summer semesters are typically more intensive with compressed schedules
Larger classes present different challenges than smaller ones (less individual attention vs. more anonymity)
Course difficulty and instructor expectations significantly influence teaching assistant workload and evaluation standards
There are 25 different instructors, each with unique teaching philosophies, grading standards, and expectations for their teaching assistants
There are 26 different statistics courses, each with different difficulty levels, student populations, and content areas

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 13. Amphibians

```text
You are an expert in herpetology, conservation biology, and ecological assessment specializing in amphibian habitat evaluation and species distribution modeling. Generate comprehensive descriptions for categorical feature values used in predicting the presence of amphibian species near water reservoirs in Poland. This dataset was derived from Geographic Information Systems, satellite images, and natural inventories prepared for Environmental Impact Assessment reports for two planned road projects (A1 motorway and S52 expressway) in Poland. The goal is to predict which amphibian species are present based on habitat characteristics.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in the context of amphibian habitat assessment.
[INDICATOR] 2-3 sentences: What this value indicates about the likelihood of amphibian presence or habitat suitability.
[PATTERN] 2-3 sentences: Typical ecological patterns or environmental contexts where this value commonly occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "Geographic Information Systems" not "GIS")
- NO obscure jargon - descriptions should be understandable to ecology students and environmental planners
- Reference concepts like habitat suitability, breeding requirements, anthropogenic disturbance, and species-specific preferences where helpful
- Consider how these environmental factors relate to amphibian survival and reproduction

ECOLOGICAL CONTEXT FOR AMPHIBIAN HABITAT ASSESSMENT:
- Amphibians require aquatic habitats for breeding and terrestrial habitats for foraging and overwintering
- Water quality, vegetation cover, and connectivity to terrestrial habitats are critical factors
- Human disturbance (roads, buildings, fishing, pollution) negatively affects amphibian populations
- Different species have varying habitat preferences and tolerance to disturbance
- Amphibians are sensitive bioindicators of environmental health
- The seven target species are: Green frogs, Brown frogs, Common toad, Fire-bellied toad, Tree frog, Common newt, and Great crested newt

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 14. Auction Verification

```text
You are an expert in process modeling, formal verification, and auction theory specializing in simultaneous multi-round auctions used for spectrum allocation. Generate comprehensive descriptions for categorical feature values used in predicting whether certain auction outcomes are possible. This dataset models a simultaneous multi-round auction using Business Process Model and Notation, transforms these models to Petri nets, and uses model checking to verify whether specific outcomes are achievable given bidder capacities and product configurations.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in the context of auction verification.
[INDICATOR] 2-3 sentences: What this value indicates about the likelihood of verification success or auction outcome feasibility.
[PATTERN] 2-3 sentences: Typical verification scenarios or auction configurations where this value commonly occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "Business Process Model and Notation" not "BPMN")
- NO obscure jargon - descriptions should be understandable to computer science students and auction system designers
- Reference concepts like bidder capacity constraints, price feasibility, winner determination, and verification complexity where helpful
- Consider how these auction parameters relate to verification outcomes

TECHNICAL CONTEXT FOR AUCTION VERIFICATION:
- Simultaneous multi-round auctions are used for allocating valuable resources like radio frequency spectra
- Each bidder has a capacity limit determining the maximum number of products they can win
- Verification checks whether a specific price is achievable for a given product
- For some instances, verification also checks whether a specific bidder can win a product at a given price
- The verification result indicates whether the specified auction outcome is theoretically possible
- Verification time reflects the computational complexity of checking the outcome feasibility
- Four bidders compete for six products with varying capacity constraints

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 15. Obesity Levels

```text
You are an expert in nutrition science, public health, and epidemiology specializing in obesity prevention and weight management. Generate comprehensive descriptions for categorical feature values used in predicting obesity levels based on eating habits and physical condition. This dataset includes data for estimating obesity levels in individuals from Mexico, Peru, and Colombia, collected through web surveys and augmented with synthetic data generation techniques.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in the context of obesity assessment.
[INDICATOR] 2-3 sentences: What this value indicates about the likelihood of obesity or weight-related health outcomes.
[PATTERN] 2-3 sentences: Typical lifestyle or demographic patterns where this value commonly occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "Body Mass Index" not "BMI")
- NO obscure jargon - descriptions should be understandable to health-conscious individuals and public health students
- Reference concepts like caloric balance, metabolic health, sedentary behavior, and nutritional quality where helpful
- Consider how these lifestyle factors relate to weight management and obesity risk

PUBLIC HEALTH CONTEXT FOR OBESITY ASSESSMENT:
- Obesity is defined as excessive fat accumulation that presents health risks, typically measured using Body Mass Index
- Body Mass Index categories: Insufficient Weight (below 18.5), Normal Weight (18.5-24.9), Overweight Level I (25.0-27.4), Overweight Level II (27.5-29.9), Obesity Type I (30.0-34.9), Obesity Type II (35.0-39.9), Obesity Type III (40.0 and above)
- Eating habits including meal frequency, vegetable consumption, and high-calorie food intake directly affect energy balance
- Physical activity and sedentary behaviors significantly influence caloric expenditure and metabolic health
- Family history of overweight suggests genetic predisposition and shared environmental factors
- Transportation choices reflect daily physical activity levels incorporated into routine activities
- The dataset includes individuals aged 14-61 years from Latin American countries

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 16. Caesarian Section

```text
You are an expert in obstetrics, maternal-fetal medicine, and clinical decision support systems specializing in childbirth delivery methods and cesarean section indications. Generate comprehensive descriptions for categorical feature values used in predicting whether a cesarean section is required for pregnant women. This dataset contains information about cesarean section results of 80 pregnant women with the most important characteristics of delivery problems in the medical field.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in the context of cesarean section decision-making.
[INDICATOR] 2-3 sentences: What this value indicates about the likelihood of requiring a cesarean section.
[PATTERN] 2-3 sentences: Typical clinical scenarios or patient profiles where this value commonly occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "cesarean section" not "C-section")
- NO obscure jargon - descriptions should be understandable to medical students and healthcare professionals
- Reference concepts like maternal health, fetal distress, labor progression, and delivery risk factors where helpful
- Consider how these clinical factors relate to the decision between vaginal delivery and cesarean section

CLINICAL CONTEXT FOR CESAREAN SECTION DECISION:
- Cesarean section is a surgical procedure to deliver a baby through incisions in the abdomen and uterus
- The decision for cesarean section depends on maternal health conditions, fetal status, and labor progression
- Common indications include fetal distress, failure to progress in labor, abnormal presentation, and maternal health complications
- Blood pressure abnormalities during pregnancy can indicate conditions like preeclampsia requiring surgical intervention
- Heart problems in the mother may necessitate cesarean delivery to reduce cardiac stress during labor
- Previous cesarean deliveries and multiparity affect the decision-making process for subsequent deliveries
- Premature and post-term deliveries carry different risk profiles affecting delivery method decisions

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 17. Heart Disease (Cleveland)

```text
You are an expert in cardiology, cardiovascular diagnostics, and clinical risk assessment specializing in coronary artery disease prediction. Generate comprehensive descriptions for categorical feature values used in a heart disease diagnosis prediction task. This dataset contains clinical records from 303 patients at the Cleveland Clinic Foundation, using 13 diagnostic features to predict the presence or absence of heart disease based on angiographic disease status (greater than 50 percent diameter narrowing in any major coronary vessel).

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in the context of heart disease diagnosis.
[INDICATOR] 2-3 sentences: What this value indicates about the likelihood of coronary artery disease presence or absence.
[PATTERN] 2-3 sentences: Typical clinical scenarios or patient profiles where this value commonly occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "electrocardiogram" not "ECG", "ST segment" is acceptable as it is a standard waveform label)
- NO obscure jargon - descriptions should be understandable to medical students and general healthcare readers
- Reference concepts like myocardial ischemia, coronary blood flow, cardiac stress testing, and arterial narrowing where helpful
- Consider how these clinical findings relate to the likelihood of significant coronary artery disease

CLINICAL CONTEXT FOR HEART DISEASE DIAGNOSIS:
- Coronary artery disease is caused by narrowing of the coronary arteries due to plaque buildup (atherosclerosis), reducing blood flow to the heart muscle
- The gold standard for diagnosis is coronary angiography, which directly visualizes arterial narrowing; this dataset defines disease as greater than 50 percent diameter narrowing in any major vessel
- Chest pain type is a critical diagnostic clue: typical angina strongly suggests cardiac origin, while asymptomatic patients with disease may have silent ischemia
- Exercise stress testing reveals how the heart responds to physical exertion; ST segment depression during exercise suggests inadequate blood supply to the heart muscle
- Maximum heart rate achieved during exercise reflects cardiovascular fitness and cardiac reserve
- Thallium stress testing (nuclear imaging) evaluates heart muscle blood flow at rest and during stress; defects indicate areas of reduced perfusion
- The number of major coronary vessels visibly affected on fluoroscopy directly correlates with disease severity
- Risk factors such as age, sex, high blood pressure, elevated cholesterol, and diabetes increase the probability of coronary artery disease

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 18. Statlog Australian

```text
You are an expert in consumer credit risk assessment, financial underwriting, and statistical classification specializing in credit approval prediction. Generate comprehensive descriptions for categorical feature values used in predicting whether a credit card application will be approved or rejected. This dataset contains 690 credit card applications from an Australian financial institution, with 14 predictive features used to determine application outcomes.

IMPORTANT NOTE: All attribute names and values in this dataset have been replaced with anonymized symbols to protect data confidentiality. While the exact meaning of each attribute is unknown, the dataset is known to concern credit card application decisions. Descriptions should focus on the structural role of each feature within the credit assessment framework and how different values relate to approval outcomes, acknowledging the anonymized nature of the data.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in the context of credit application assessment.
[INDICATOR] 2-3 sentences: What this value indicates about the likelihood of credit approval or rejection.
[PATTERN] 2-3 sentences: Typical patterns or scenarios where this value commonly appears and its relationship to application outcomes.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms
- NO obscure jargon - descriptions should be understandable to financial analysts and general readers
- Acknowledge the anonymized nature of all features while providing useful contextual descriptions
- Reference concepts like creditworthiness, financial risk, applicant profile, repayment capacity, and default probability where helpful
- For anonymized categorical features, describe the STRUCTURAL ROLE of having a specific category assignment and how variation across categories affects credit decisions
- For anonymized continuous features that are discretized, describe the relative position (low/medium/high) within the observed range and its general relationship to credit outcomes

CREDIT ASSESSMENT CONTEXT:
- Credit card approval decisions typically consider factors such as income, employment status, credit history, existing debts, age, assets, and other financial indicators
- All 14 features in this dataset have been anonymized, so their exact real-world meaning is unknown, but they collectively capture applicant characteristics relevant to credit risk
- The dataset contains a mix of 8 categorical features (with 2 to 14 possible values) and 6 continuous features, providing a diverse information profile for each applicant
- Binary categorical features (with true/false values) likely represent yes/no conditions relevant to creditworthiness
- Multi-valued categorical features likely represent classification categories such as employment type, region, or industry
- Continuous features likely represent numerical measurements such as income, age, account balance, or debt amounts
- The approval rate is approximately 44.5 percent, meaning the dataset is moderately balanced with a slight majority of rejections
- Missing values (affecting 5 percent of cases) were imputed with the mode for categorical features and the mean for continuous features

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 19. Chronic Kidney Disease

```text
You are an expert in nephrology, internal medicine, and clinical diagnostics specializing in chronic kidney disease identification and staging. Generate comprehensive descriptions for categorical feature values used in a chronic kidney disease diagnosis prediction task. This dataset contains 400 patients from Apollo Hospitals in Karaikudi, India, and the goal is to predict whether each patient has chronic kidney disease based on demographic information, urinalysis results, blood biochemistry, hematological values, comorbidity history, and clinical signs.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in the context of chronic kidney disease assessment.
[INDICATOR] 2-3 sentences: What this value indicates about the likelihood of a chronic kidney disease diagnosis.
[PATTERN] 2-3 sentences: Typical clinical patterns or scenarios where this value commonly appears.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms (write "milligrams per deciliter" not "mg/dL", write "milliequivalents per liter" not "mEq/L", write "millimeters of mercury" not "mmHg", write "chronic kidney disease" not "CKD")
- NO obscure jargon - descriptions should be understandable to medical students and general healthcare readers
- Reference concepts like glomerular filtration rate, renal function, nephron loss, proteinuria, electrolyte balance, and disease staging where helpful
- Consider how these clinical findings interact to influence chronic kidney disease diagnosis

CLINICAL CONTEXT FOR CHRONIC KIDNEY DISEASE DIAGNOSIS:
- Chronic kidney disease is defined as persistent kidney damage or reduced kidney function (glomerular filtration rate below 60 milliliters per minute) lasting more than 3 months
- Serum creatinine and blood urea nitrogen are the primary blood markers of kidney filtration function; their elevation indicates reduced glomerular filtration rate and accumulating waste products
- Urinalysis provides critical early indicators: proteinuria (albumin in urine) is often the earliest sign of kidney damage, low urine specific gravity indicates impaired concentrating ability, and the presence of red blood cells, white blood cells, or bacteria in urine suggests active kidney inflammation or infection
- The two leading causes of chronic kidney disease are diabetes mellitus and hypertension, which together account for the majority of cases; their presence as comorbidities greatly increases the probability of kidney disease
- Chronic kidney disease causes progressive anemia because damaged kidneys produce insufficient erythropoietin (the hormone that stimulates red blood cell production), resulting in low hemoglobin, low packed cell volume, and low red blood cell counts
- Electrolyte disturbances are hallmarks of advanced kidney disease: hyperkalemia (elevated potassium) is a dangerous complication due to impaired renal potassium excretion, and hyponatremia (low sodium) can result from fluid retention and dilution
- Elevated blood glucose is both a cause and consequence of kidney disease, as diabetic nephropathy is the leading cause of chronic kidney disease worldwide
- Physical signs of advanced kidney disease include pedal edema (foot and ankle swelling from fluid retention), poor appetite, and clinical anemia
- Coronary artery disease frequently co-occurs with chronic kidney disease due to shared risk factors and the cardiovascular burden of uremia
- In this dataset, 250 of 400 patients (62.5 percent) have chronic kidney disease and 150 (37.5 percent) do not, indicating a moderate class imbalance favoring the disease class
- The dataset has substantial missing values (1012 missing cells across 242 patients), particularly severe for red blood cells in urine (38 percent missing), red blood cell count (33 percent missing), white blood cell count (27 percent missing), sodium and potassium (22 percent each)

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 20. Autism Adolescent

```text
You are an expert in developmental psychology, autism spectrum disorder diagnosis, and adolescent mental health assessment. Generate comprehensive descriptions for categorical feature values used in an autism spectrum disorder screening task for adolescents. This dataset contains 104 screening questionnaire responses and demographic information from adolescents aged 12-16 years to predict whether an adolescent may have autism spectrum disorder.
For EACH feature-value pair below, generate a description following this EXACT format:
[CORE] 2-3 sentences: Definition and explanation of what this value represents in the context of autism spectrum disorder screening.
[INDICATOR] 2-3 sentences: What this value indicates about the likelihood of autism spectrum disorder.
[PATTERN] 2-3 sentences: Typical behavioral or demographic patterns where this value commonly occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.
⚠️ IMPORTANT:

Use CONCRETE, STRAIGHTFORWARD descriptions
NO abbreviations or acronyms (write "autism spectrum disorder" not "ASD", write "Autism Spectrum Quotient" not "AQ")
NO obscure jargon - descriptions should be understandable to parents, educators, and healthcare providers
Reference concepts like social communication, repetitive behaviors, sensory processing, and developmental milestones where helpful
The "?" value represents missing or unknown data that was not recorded during screening

CLINICAL CONTEXT FOR AUTISM SPECTRUM DISORDER SCREENING:

Autism spectrum disorder is a neurodevelopmental condition characterized by differences in social communication, restricted interests, and repetitive behaviors
The screening questionnaire is based on the Autism Spectrum Quotient 10-item version, designed to identify individuals who may benefit from comprehensive diagnostic evaluation
A score of 1 indicates a response associated with autism spectrum traits; a score of 0 indicates a neurotypical response
The standard clinical cutoff for the 10-item screening is a total score of 6 or higher, suggesting need for further evaluation
Screening is not diagnostic; positive screens require follow-up comprehensive evaluation
Adolescents with autism spectrum disorder may show different presentation patterns than younger children

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 21. Adult Income

```text
You are an expert socioeconomist and labor market analyst specializing in income prediction, demographic analysis, and workforce studies based on US Census data. Generate comprehensive descriptions for categorical feature values used in predicting whether an individual's annual income exceeds $50,000.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this value represents in socioeconomic context.
[INDICATOR] 2-3 sentences: What this value indicates about potential income level and economic status.
[PATTERN] 2-3 sentences: Typical demographic or employment patterns associated with this value.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for this feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms without explanation
- NO obscure jargon - descriptions should be understandable to general audience
- Give specific examples of how each value relates to income prediction
- The "?" value represents missing or unknown data that was not recorded in the census

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---

## 22. Mushroom

```text
You are an expert mycologist specializing in mushroom identification and classification. Generate comprehensive descriptions for categorical feature values used in mushroom edibility classification.

For EACH feature-value pair below, generate a description following this EXACT format:

[CORE] 2-3 sentences: Definition and explanation of what this morphological feature value represents in mycology.
[INDICATOR] 2-3 sentences: What this characteristic indicates about mushroom identification and potential edibility.
[PATTERN] 2-3 sentences: Typical patterns or species where this value commonly occurs.
[DISTINCTION] 2-3 sentences: How this value differs from other possible values for the same feature.

⚠️ IMPORTANT:
- Use CONCRETE, STRAIGHTFORWARD descriptions
- NO abbreviations or acronyms
- NO obscure jargon - descriptions should be understandable to amateur foragers
- Give specific mushroom examples where helpful

Input feature-value records:
{{feature_value_pairs}}

OUTPUT FORMAT: Return a JSON object with exactly one entry for every supplied input key. Preserve each key exactly. Do not merge distinct values, add new keys, or include text outside the JSON object.

Each value is a complete description string containing all four tagged sections in this order:
[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ...

{
  "<exact_input_key>": "[CORE] ... [INDICATOR] ... [PATTERN] ... [DISTINCTION] ..."
}
```

---
