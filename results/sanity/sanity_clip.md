# Sanity check: clip

6 random test images (seed 42), top-5 KB neighbours.

## Query 1: `2fc14cca83440e9a`
**Query description (ground truth, not used for search):** This is from the oral. This image shows dentigerous cyst. Oral is present.

| rank | score | KB image | description |
|---|---|---|---|
| 1 | 0.853 | `a809dc84b2efe6a3` | This is from the oral. This image shows sialolith. Oral is present. |
| 2 | 0.846 | `bc94053f5caf3d92` | This is from the oral. This image shows osteosarcoma. Oral is present. |
| 3 | 0.843 | `732caf47737be18c` | This is from the oral. This image shows sialolith. Oral is present. |
| 4 | 0.839 | `ca4a53fd68ba1374` | This is from the oral. This image shows metastatic adenocarcinoma. Oral is present. |
| 5 | 0.827 | `dbbeebfae7171bde` | This image shows marfans syndrome. Cardiovascular is present. Aorta is present. This is from the aorta. |

Top text hits for the query image (image -> text):
- (0.301, qa) This image shows esophagus, mallory-weiss tears.
- (0.298, qa) This image shows arm, lightning strike - ferning.
- (0.297, qa) This image shows unopened larynx viewed from hypopharynx mass of necrotic tissue.

## Query 2: `c7c8b57c2a1dadda`
**Query description (ground truth, not used for search):** This image shows heart. This image shows heart, papillary muscle, fibrosis, chronic ischemic heart disease. Cardiovascular is present. Where is this in? In heart.

| rank | score | KB image | description |
|---|---|---|---|
| 1 | 0.953 | `836f6c532ad9d85c` | This image shows adrenal gland. This image shows adrenal gland, normal histology. Endocrine is present. Where is this part in the figure? Endocrine system. |
| 2 | 0.951 | `d82d56753b9c66c3` | This image shows lung. This image shows lung, phlebosclerosis. Respiratory is present. This is from the lung. |
| 3 | 0.949 | `c861c24ee7cb7aaf` | What appears benign? This typical lesion. Does this typical lesion appear benign? Yes. Breast is present. Intraductal papillomatosis is present. Where is this a... |
| 4 | 0.949 | `b0f3203ea45b5a05` | This image shows bacterial meningitis. Nervous is present. This is from the nervous. |
| 5 | 0.948 | `f59777d72bf63851` | This image shows lung. This image shows lung, pulmonary artery thickening and hypertrophy in patient with pulmonary hypertension. Respiratory is present. This i... |

Top text hits for the query image (image -> text):
- (0.334, qa) This image shows kidney glomerulus, thickened and hyalinized basement membranes fibrin caps due to diabetes mellitus.
- (0.334, qa) This image shows kidney glomerulus, thickened and hyalinized basement membranes fibrin caps due to diabetes mellitus.
- (0.334, qa) This image shows kidney glomerulus, thickened and hyalinized basement membranes fibrin caps due to diabetes mellitus.

## Query 3: `5fb7ee4d3cb85384`
**Query description (ground truth, not used for search):** What is concentric thickening of the left ventricular wall causing? Reduction in lumen size. What is causing reduction in lumen size? Concentric thickening of the left ventricular wall. There is marked concentric thickening of the left ventricular wall causing reduction in lumen size. What are shown...

| rank | score | KB image | description |
|---|---|---|---|
| 1 | 0.957 | `ab8e660d489fd342` | What is enlarged? The left atrium. Is the left atrium enlarged? Yes. What bulges into the left ventricular outflow tract, giving rise to a banana-shaped ventric... |
| 2 | 0.938 | `a5ba267837967cc9` | One cusp has a partial fusion at whose center? Its. |
| 3 | 0.932 | `63e6067b21f0269d` | What have been distorted by the enlarged right ventricle? The shape and volume of the left ventricle. What have the shape and volume of the left ventricle been ... |
| 4 | 0.926 | `6bc61608b9f2081b` | This image shows pulmonary thromboemboli. Respiratory is present. This is from the lung. |
| 5 | 0.924 | `4b9eb8a0510c395c` | This image shows normal stomach. Gastrointestinal is present. Where does this belong to? Gastrointestinal system. |

Top text hits for the query image (image -> text):
- (0.347, qa) This image shows large areas of infarction without appearance of severe congestion liver which is brownish color perhaps...
- (0.343, qa) This image shows whole spleen massively enlarged.
- (0.343, qa) This image shows section through spleen with large well shown healing infarct.

## Query 4: `c1ff6d2911d52e15`
**Query description (ground truth, not used for search):** This image shows kidney. This image shows kidney, obliterative endarteritis - sclerodema. This is from the urinary.

| rank | score | KB image | description |
|---|---|---|---|
| 1 | 0.898 | `eea5ebde84bf19a8` | This image shows liver. This image shows liver, metastatic breast cancer. Hepatobiliary is present. |
| 2 | 0.895 | `27a5c3a96d32db95` | This image shows kidney. This image shows kidney, congestion and blurring of the corticomedullary junction. This is from the urinary. |
| 3 | 0.890 | `6b7fc3ae7835da0c` | This image shows heart. What left ventricular hypertrophy? Marked. What is marked left? Ventricular hypertrophy. Is marked left ventricular hypertrophy? Yes. Ca... |
| 4 | 0.882 | `62821c60e08e2443` | Hematologic is present. Spleen is present. Infarct is present. Where is this part in? Spleen. |
| 5 | 0.880 | `50243325f3ef03a6` | This image shows breast cancer metastasis to liver. Hepatobiliary is present. |

Top text hits for the query image (image -> text):
- (0.367, qa) This image shows liver, adult polycystic kidney.
- (0.366, qa) This image shows pancreatic fat necrosis, transplanted pancreas.
- (0.365, qa) This image shows kidney, adult polycystic kidney.

## Query 5: `c16dbecea94892e9`
**Query description (ground truth, not used for search):** This image shows excellent photo of pleomorphic spindle cell tumor with storiform pattern. How does this image show excellent photo of pleomorphic spindle cell tumor? With storiform pattern. Female reproductive is present. Uterus is present. Leiomyosarcoma is present. This is from the female reprodu...

| rank | score | KB image | description |
|---|---|---|---|
| 1 | 0.978 | `aff0d23dc1ad618f` | This image shows diffuse infiltrate. Endocrine is present. Adrenal is present. Malignant lymphoma is present. Where is this part in the figure? Endocrine system... |
| 2 | 0.969 | `e29474400c557d3e` | What is spindled to polygonal cells? Anaplastic. What does undifferentiated pleomorphic sarcoma show? Anaplastic spindled to polygonal cells. Does undifferentia... |
| 3 | 0.967 | `3c42773202812622` | This image shows thymus. What induce involution in baby with hyaline membrane disease? Stress. What do stress induce? Involution in baby with hyaline membrane d... |
| 4 | 0.966 | `00b3d99fb0f20b0e` | This image shows predominant epithelial excellent histology. Hematologic is present. Thymus is present. Thymoma is present. |
| 5 | 0.966 | `24b5b501e924282c` | This image shows typical necrotizing granulomas. Lymph node is present. Tuberculosis is present. |

Top text hits for the query image (image -> text):
- (0.339, qa) This image shows tumor mass with a large amount of necrosis.
- (0.338, description) This image shows photo of face and neck with multiple nodular lesions consisting of neoplastic plasma cells iga type 73y...
- (0.338, qa) This image shows typical necrotizing granulomas.

## Query 6: `c98e4d75c35d4f37`
**Query description (ground truth, not used for search):** This image shows necrotic central mass with thin fibrous capsule not all that typical 91yo. Female reproductive is present. Ovary is present. Benign cystic teratoma is present. Where does this part belong to? Female reproductive system.

| rank | score | KB image | description |
|---|---|---|---|
| 1 | 0.951 | `4d206491c5e1fbc4` | This image shows opened uterus and vagina with pedunculated polyp extending from cervix into vagina 72yobf. Female reproductive is present. Where does this part... |
| 2 | 0.949 | `8f14b8b521f97159` | How many quite small typical probably due to mumps have no history at this time? One. What have no history at this time? Cut surface both testicles on normal an... |
| 3 | 0.947 | `a9a88604797cbd06` | This is from the oral. This image shows tongue and unopened larynx with blood clot over larynx chronic myeloproliferative disease with acute trans-formation and... |
| 4 | 0.946 | `5762b9581e7c839f` | Why does this image show opened cervix and endometrium with necrotic tissue five weeks post section? Because of brain hemorrhage 40 gestation 29 yo hypertensive... |
| 5 | 0.945 | `f05548ce3a1333f8` | What opened ovarian cyst with two or three teeth? Fixed tissue. How many teeth is fixed tissue opened ovarian cyst with two or? Three. What is fixed tissue open... |

Top text hits for the query image (image -> text):
- (0.347, qa) This image shows tumor mass with a large amount of necrosis.
- (0.346, qa) This image shows heart, metastatic mesothelioma.
- (0.346, qa) This image shows spleen, metastasis of malignant melanoma.

## Text -> image queries

**"adenocarcinoma of the colon"**
- 0.350 `b6167c8c351439d7`: This image shows large mass lobular tumor lung primary. Female reproductive is present. Ovary is present. Metastatic car...
- 0.346 `a8e4d0ef48978403`: This image shows opened abdominal cavity with extensive tumor implants on omentum and bowel. Peritoneum is present. Carc...
- 0.343 `e01fb83ce8549c10`: What is markedly enlarged? The kidney. Is the kidney markedly enlarged? Yes.

**"liver cirrhosis"**
- 0.360 `281de2699ebbfd79`: Hematologic is present. Spleen is present. Acute myelogenous leukemia is present. Where is this part in? Spleen.
- 0.353 `5b4662818fd93081`: This image shows excellent example of old spleen infarct. Hematologic is present. Where is this part in? Spleen.
- 0.350 `cb456eefee8feb8b`: This image shows spleen, normal. Hematologic is present. Where is this part in? Spleen.

**"glomerulus in the kidney"**
- 0.338 `b925b535f9ed3a67`: Why does this image show kidney glomerulus, thickened and hyalinized basement membranes fibrin caps? Due to diabetes mel...
- 0.338 `0f3d44247175d147`: Why does this image show kidney glomerulus, thickened and hyalinized basement membranes fibrin caps? Due to diabetes mel...
- 0.336 `63aefa718189a5f1`: This image shows atn and calcium deposits. Urinary is present. This is from the urinary.

**"gross photo of the heart"**
- 0.333 `22978d1ffb7f0b3b`: This image shows cut surface of uterus several lesions. Female reproductive is present. Leiomyoma is present. Where does...
- 0.331 `25e104af22c2dbeb`: How many vessel does this image show congestive heart failure, coronary artery disease? Three. This image shows congesti...
- 0.330 `cb456eefee8feb8b`: This image shows spleen, normal. Hematologic is present. Where is this part in? Spleen.
