# Sanity check: plip

6 random test images (seed 42), top-5 KB neighbours.

## Query 1: `2fc14cca83440e9a`
**Query description (ground truth, not used for search):** This is from the oral. This image shows dentigerous cyst. Oral is present.

| rank | score | KB image | description |
|---|---|---|---|
| 1 | 0.882 | `a809dc84b2efe6a3` | This is from the oral. This image shows sialolith. Oral is present. |
| 2 | 0.877 | `9a1ca8db0c2e5809` | This is from the oral. This image shows adenomatoid odontogenic tumor. Oral is present. |
| 3 | 0.875 | `fd71f4d5f93b9a0b` | This is from the oral. This image shows globulomaxillary cyst. Oral is present. |
| 4 | 0.871 | `ca4a53fd68ba1374` | This is from the oral. This image shows metastatic adenocarcinoma. Oral is present. |
| 5 | 0.870 | `f2f2a2959489ee1f` | This image shows immunoelectrophoresis showing monoclonal band which is an igg case of multiple myeloma. Hematologic is present. Blood is present. Monoclonal ga... |

Top text hits for the query image (image -> text):
- (0.300, qa) There are no deposits.
- (0.296, qa) This image shows oil wrights.
- (0.279, qa) What stain? Silver.

## Query 2: `c7c8b57c2a1dadda`
**Query description (ground truth, not used for search):** This image shows heart. This image shows heart, papillary muscle, fibrosis, chronic ischemic heart disease. Cardiovascular is present. Where is this in? In heart.

| rank | score | KB image | description |
|---|---|---|---|
| 1 | 0.939 | `53a23367e849f22d` | This image shows heart. This image shows heart, fibrosis, chronic ischemic heart disease. Cardiovascular is present. Where is this in? In heart. |
| 2 | 0.927 | `d49743d43af90eff` | This image shows brain. This image shows brain, encephalomalasia. Nervous is present. This is from the nervous. |
| 3 | 0.920 | `971bde73c8130f66` | This image shows brain. This image shows brain, old infarcts, embolic. Nervous is present. This is from the nervous. |
| 4 | 0.919 | `1777ac6e33adbfd0` | This image shows thyroid. This image shows thyroid, nodular hyperplasia. Endocrine is present. Where is this part in the figure? Endocrine system. |
| 5 | 0.916 | `b6e8bb0293a78ec0` | This image shows uterus. This image shows uterus, leiomyoma. Female reproductive is present. This is from the female reproductive system. |

Top text hits for the query image (image -> text):
- (0.305, qa) This image shows meningococcemia, petechia on serosal surface of abdominal viscera.
- (0.296, description) This image shows fixed tissue inferior view of cerebral hemisphere with cerebellum and brainstexcised. Endocrine is pres...
- (0.293, qa) Is right leaf of diaphragm reflected to show flat mass of yellow green pus quite good example? Yes.

## Query 3: `5fb7ee4d3cb85384`
**Query description (ground truth, not used for search):** What is concentric thickening of the left ventricular wall causing? Reduction in lumen size. What is causing reduction in lumen size? Concentric thickening of the left ventricular wall. There is marked concentric thickening of the left ventricular wall causing reduction in lumen size. What are shown...

| rank | score | KB image | description |
|---|---|---|---|
| 1 | 0.960 | `ab8e660d489fd342` | What is enlarged? The left atrium. Is the left atrium enlarged? Yes. What bulges into the left ventricular outflow tract, giving rise to a banana-shaped ventric... |
| 2 | 0.946 | `49af175ac1e868e9` | This image shows lung. This image shows lung, squamous cell carcinoma. Respiratory is present. This is from the lung. |
| 3 | 0.941 | `e9f6c4971b4d9b50` | Female reproductive is present. Uterus is present. Intrauterine contraceptive device is present. Where does this belong to? Female reproductive system. |
| 4 | 0.939 | `1ca4f7fb630c198e` | What does this image leave? Both leaves of diaphragm one covered by purulent exudate and the other with multiple tumor nodules. This image shows both leaves of ... |
| 5 | 0.937 | `2e42f840b2d7788b` | This image shows horseshoe kidney in an adult. This is from the urinary. |

Top text hits for the query image (image -> text):
- (0.314, description) This image shows x-ray postmortextensive lesions in x-ray of whole heart. This image shows x-ray postmortextensive lesio...
- (0.306, qa) This image shows x-ray postmortextensive lesions in this x-ray of whole heart.
- (0.302, qa) Does the left ventricle have a grossly normal appearance in this heart? Yes.

## Query 4: `c1ff6d2911d52e15`
**Query description (ground truth, not used for search):** This image shows kidney. This image shows kidney, obliterative endarteritis - sclerodema. This is from the urinary.

| rank | score | KB image | description |
|---|---|---|---|
| 1 | 0.925 | `ee7f0ba965b28166` | This image shows amyloid. This image shows amyloid, liver, spleen, and kidney. Hepatobiliary is present. |
| 2 | 0.922 | `cc2d146308ef2ea3` | This image shows kidney. This image shows kidney, obliterative endarteritis - sclerodema. This is from the urinary. |
| 3 | 0.918 | `b5cf28397a0e91ee` | This image shows left - native end stage kidneys right - renal allograft abdominal. This is from the urinary. |
| 4 | 0.913 | `5d2be55c2f890fd3` | This image shows amyloid. This image shows amyloid, liver, spleen, and kidney. Hepatobiliary is present. |
| 5 | 0.912 | `5a1cd8971df05e70` | This image shows lung. This image shows lung, diffuse alveolar damage and abscess. Respiratory is present. This is from the lung. |

Top text hits for the query image (image -> text):
- (0.304, description) This image shows liver. This image shows liver, macronodular cirrhosis, hcv - transjugular intrahepatic portocaval shunt...
- (0.299, qa) This image shows liver, macronodular cirrhosis, hcv - transjugular intrahepatic portocaval shunt tips.
- (0.297, qa) Does cut section show lobules of translucent gelatinous light brown parenchyma and areas of haemorrhage? Yes.

## Query 5: `c16dbecea94892e9`
**Query description (ground truth, not used for search):** This image shows excellent photo of pleomorphic spindle cell tumor with storiform pattern. How does this image show excellent photo of pleomorphic spindle cell tumor? With storiform pattern. Female reproductive is present. Uterus is present. Leiomyosarcoma is present. This is from the female reprodu...

| rank | score | KB image | description |
|---|---|---|---|
| 1 | 0.916 | `bb5be4bbae3e2923` | This image shows stomach primary. Lymph node is present. Metastatic carcinoma is present. |
| 2 | 0.908 | `00b3d99fb0f20b0e` | This image shows predominant epithelial excellent histology. Hematologic is present. Thymus is present. Thymoma is present. |
| 3 | 0.903 | `aff0d23dc1ad618f` | This image shows diffuse infiltrate. Endocrine is present. Adrenal is present. Malignant lymphoma is present. Where is this part in the figure? Endocrine system... |
| 4 | 0.900 | `a679aa535f83d5b9` | This image shows lung. This image shows lung, histoplasma pneumonia. Respiratory is present. This is from the lung. |
| 5 | 0.900 | `84e913492280041b` | This image shows localization of cytomegaly well shown. Endocrine is present. Adrenal is present. Where is this part in the figure? Endocrine system. What well ... |

Top text hits for the query image (image -> text):
- (0.288, qa) How does this image show enlarged spleen? With rather obvious infiltrate.
- (0.284, description) This image shows diffuse infiltrate. Endocrine is present. Adrenal is present. Malignant lymphoma is present. Where is t...
- (0.279, qa) Does the surrounding zone show granulation tissue and gliosis? Yes.

## Query 6: `c98e4d75c35d4f37`
**Query description (ground truth, not used for search):** This image shows necrotic central mass with thin fibrous capsule not all that typical 91yo. Female reproductive is present. Ovary is present. Benign cystic teratoma is present. Where does this part belong to? Female reproductive system.

| rank | score | KB image | description |
|---|---|---|---|
| 1 | 0.949 | `5654e60d4b7f90d5` | How many loops does this image show macerated stillborn with of cord around neck good photo? Two. How does this image show macerated stillborn? With two loops o... |
| 2 | 0.948 | `273f958dfa2aad22` | What is obvious? External view of gland with knife cuts into parenchyma hemorrhage. Is external view of gland with knife cuts into parenchyma hemorrhage obvious... |
| 3 | 0.941 | `8207b759d75912b9` | This image shows large yellow lesion probably several weeks of age. Hematologic is present. Spleen is present. Infarct is present. Where is this part in? Spleen... |
| 4 | 0.940 | `0a231ff6ff287707` | How many loops does this image show close-up of of umbilical cord around neck? Two. This image shows close-up of two loops of umbilical cord around neck. Stillb... |
| 5 | 0.939 | `2666cc4eed95e806` | This image shows close-up of uterus and ovaries with metastatic carcinoma on peritoneal surface. How does this image show close-up of uterus and ovaries? With m... |

Top text hits for the query image (image -> text):
- (0.301, qa) This image shows two halves of kidney with superior pole very hemorrhagic tumor.
- (0.301, qa) This image shows heart, myocardial infarction, surgery to repair interventricular septum rupture.
- (0.301, qa) This image shows heart, myocardial infarction, surgery to repair interventricular septum rupture.

## Text -> image queries

**"adenocarcinoma of the colon"**
- 0.282 `83a01f1133dce2d3`: This image shows stress ulcers. This image shows stress ulcers, stomach. Gastrointestinal is present. Where does this be...
- 0.281 `5cc62acfe24ebdef`: What is crowded in between larger benign glands? Small glands. What is are the small glands crowded in between? Larger b...
- 0.280 `1af50a856fbc9205`: What contain mature cells from endodermal, mesodermal, and ectodermal lines? Testicular teratomas. What do testicular te...

**"liver cirrhosis"**
- 0.297 `83246ff2257c288a`: What is heavy and enlarged in size? Spleen. Is the spleen heavy and enlarged in size? Yes. Is the colour of sectioned su...
- 0.288 `f2685d72f970242e`: This image shows good starry sky detail in large lymphocytes not so good. Lymph node is present. Burkitts lymphoma is pr...
- 0.288 `f3be642ef31add55`: What shows a characteristic nested of cells separated by fibrovascular septa? Tumour. What does the tumour show? A chara...

**"glomerulus in the kidney"**
- 0.308 `5ae3948676be3f42`: What shows inflammatory cells within the capillary loops glomerulitis, accumulation of mesangial matrix, and duplication...
- 0.299 `b41393bf6606bd04`: What is manifested by inflammatory cells in the inter-stitium and between epithelial cells of the tubules tubulitis? Acu...
- 0.298 `7d950b9244497662`: What do interstitial fibrosis and tubular atrophy result from? Arteriosclerosis of arteries and arterioles in a chronica...

**"gross photo of the heart"**
- 0.319 `4364106ad867b66c`: This image shows heart. This image shows heart, fibrosis, chronic rheumatic heart disease. Cardiovascular is present. Wh...
- 0.311 `c1670473bc850234`: This image shows normal lung. Respiratory is present. This is from the lung.
- 0.307 `714cd3e48ca4c08b`: What reflected to show flat mass of yellow green pus quite good example? Right leaf diaphragm. What is right leaf of dia...
