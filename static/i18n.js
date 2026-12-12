/**
 * PhytoMedic Plant Disease Classification - i18n Localization Engine
 * =================================================================
 * Centralized internationalization module supporting English and Marathi (मराठी).
 * Handles dynamic DOM localization, multi-crop disease name mapping (Sugarcane, Cotton, Soybean),
 * agronomic guidance translation, and language persistence via localStorage.
 */

(function (window) {
    'use strict';

    const STORAGE_KEY = 'phytomedic_lang';
    let currentLang = 'en';

    // Inlined translation dictionaries for zero-latency synchronous initialization and file:// compatibility
    const TRANSLATIONS = {
        en: {
        "app": {
                "title": "PhytoMedic - AI Plant Health Intelligence",
                "tagline": "AI Plant Health Intelligence",
                "heroBadge": "Hybrid CNN + Transformer Powered",
                "heroTitle": "Early Crop Disease Diagnosis with <span class=\"gradient-text\">Precision AI</span>",
                "heroSubtitle": "Upload leaf imagery to instantly detect plant pathologies, analyze multi-class probability distributions, and receive agronomic treatment guidelines."
        },
        "nav": {
                "diagnose": "Diagnose",
                "crops": "Crops",
                "guide": "Disease Guide"
        },
        "status": {
                "checking": "Checking API...",
                "ready": "API Ready (Option A Loaded)",
                "disconnected": "API Disconnected",
                "error": "Server returned error"
        },
        "cropsSection": {
                "badge": "Crop Selection",
                "title": "Select Target Crop",
                "subtitle": "Choose the crop type to load specialized neural diagnostic weights.",
                "activeModel": "Active Model",
                "roadmap": "Roadmap",
                "sugarcane": {
                        "name": "Sugarcane",
                        "scientific": "Saccharum officinarum",
                        "classes": "5 Classes",
                        "accuracy": "98.68% Test Acc",
                        "selected": "Selected for Diagnosis"
                },
                "cotton": {
                        "name": "Cotton",
                        "scientific": "Gossypium hirsutum",
                        "classes": "4 Classes",
                        "accuracy": "Transfer Learning Model",
                        "selected": "Selected for Diagnosis",
                        "diseases": "Bacterial Blight, Fusarium Wilt, Curl Virus",
                        "activeModel": "Active Model"
                },
                "soybean": {
                        "name": "Soybean",
                        "scientific": "Glycine max",
                        "classes": "6 Classes",
                        "accuracy": "Transfer Learning Model",
                        "selected": "Selected for Diagnosis",
                        "diseases": "Rust, Mosaic, Septoria, Frogeye, Pest Attack",
                        "activeModel": "Active Model"
                }
        },
        "workspace": {
                "badge": "Diagnostic Center",
                "title": "Sugarcane Leaf Health Analysis",
                "titleSugarcane": "Sugarcane Leaf Health Analysis",
                "titleCotton": "Cotton Leaf Health Analysis",
                "titleSoybean": "Soybean Leaf Health Analysis",
                "subtitle": "Provide a leaf photo to classify Healthy tissue or identify Mosaic, Red Rot, Rust, or Yellow Leaf disease.",
                "subtitleSugarcane": "Provide a sugarcane leaf photo to detect Healthy cane or identify Mosaic, Red Rot, Rust, or Yellow Leaf disease.",
                "subtitleCotton": "Provide a cotton leaf photo to detect Healthy foliage or identify Bacterial Blight, Fusarium Wilt, or Curl Virus.",
                "subtitleSoybean": "Provide a soybean leaf photo to detect Healthy crop or identify Rust, Mosaic Virus, Septoria Brown Spot, Frogeye Leaf Spot, or Pest Attack.",
                "inputTitle": "Leaf Image Input",
                "step1": "Step 1 of 2",
                "step2": "Step 2 of 2",
                "dropHeading": "Drag & drop leaf photo here",
                "or": "or",
                "browse": "Browse Files",
                "supportedFormats": "Supported formats: JPG, JPEG, PNG, WebP (Max 15MB)",
                "removeImage": "Remove image",
                "quickTest": "Quick Test with Real Samples:",
                "detectBtn": "Detect Disease",
                "resetBtn": "Reset",
                "outputTitle": "Diagnostic Output"
        },
        "placeholder": {
                "title": "Awaiting Leaf Imagery",
                "desc": "Upload a sugarcane leaf image on the left and click <strong>Detect Disease</strong> to run real-time inference via the Option A Hybrid Model.",
                "descSugarcane": "Upload a sugarcane leaf image on the left and click <strong>Detect Disease</strong> to run real-time inference via the Option A Hybrid Model.",
                "descCotton": "Upload a cotton leaf image on the left and click <strong>Detect Disease</strong> to run real-time inference via the DenseNet121 model.",
                "descSoybean": "Upload a soybean leaf image on the left and click <strong>Detect Disease</strong> to run real-time inference via the DenseNet121 model.",
                "spec": "DenseNet121 + 2-Token Transformer | 1152-D Fusion",
                "specSugarcane": "DenseNet121 + 2-Token Transformer | 1152-D Fusion",
                "specCotton": "DenseNet121 Deep Neural Network | 4 Disease Classes",
                "specSoybean": "DenseNet121 Deep Neural Network | 6 Disease Classes"
        },
        "loading": {
                "title": "Analyzing Leaf Biomarkers...",
                "step1": "1024-D CNN Feature Extraction",
                "step2": "2-Token Transformer Self-Attention",
                "step3": "1152-D Fusion Classification"
        },
        "result": {
                "cropIndicator": "Sugarcane Crop",
                "cropIndicatorSugarcane": "Sugarcane Crop",
                "cropIndicatorCotton": "Cotton Crop",
                "cropIndicatorSoybean": "Soybean Crop",
                "confidenceLabel": "Confidence",
                "probHeading": "Class Probability Distribution",
                "advisoryHeading": "Pathology Summary & Agronomic Guidance",
                "labelPathogen": "Pathogen:",
                "labelSymptoms": "Symptoms:",
                "labelAction": "Recommended Action:",
                "lowConfidenceWarning": "Prediction confidence is below optimal threshold. Please upload a clearer, well-lit image of the leaf for higher accuracy."
        },
        "diseaseNames": {
                "Healthy": "Healthy Cane",
                "Mosaic": "Sugarcane Mosaic",
                "RedRot": "Red Rot Disease",
                "Rust": "Common Sugarcane Rust",
                "Yellow": "Yellow Leaf Disease",
                "Healthy Soybean": "Healthy Soybean",
                "Soybean_Healthy": "Healthy Soybean",
                "Soybean_Rust": "Soybean Rust",
                "Mosaic Virus": "Soybean Mosaic Virus",
                "Septoria Brown Spot": "Septoria Brown Spot",
                "Frogeye Leaf Spot": "Frogeye Leaf Spot",
                "Caterpillar/Semilooper Pest Attack": "Caterpillar & Semilooper Pest Attack",
                "Healthy Cotton": "Healthy Cotton",
                "Cotton_Healthy": "Healthy Cotton",
                "Bacterial Blight": "Cotton Bacterial Blight",
                "Fusarium Wilt": "Fusarium Wilt",
                "Curl Virus": "Cotton Leaf Curl Virus"
        },
        "sampleChips": {
                "redrot": "Red Rot",
                "mosaic": "Mosaic",
                "rust": "Rust",
                "yellow": "Yellow Leaf",
                "healthy": "Healthy",
                "document": "Non-Leaf (Doc Test)",
                "cotton_bacterial": "Bacterial Blight",
                "cotton_healthy": "Healthy Cotton",
                "cotton_fusarium": "Fusarium Wilt",
                "cotton_curl": "Curl Virus",
                "soybean_healthy": "Healthy Soybean",
                "soybean_rust": "Soybean Rust",
                "soybean_mosaic": "Mosaic Virus",
                "soybean_septoria": "Septoria Spot",
                "soybean_frogeye": "Frogeye Spot",
                "soybean_pest": "Pest Attack"
        },
        "advisory": {
                "Healthy": {
                        "title": "Healthy Sugarcane",
                        "severity": "healthy",
                        "badgeText": "Optimal Foliage",
                        "pathogen": "None (Healthy Tissue)",
                        "symptoms": "Normal green leaf lamina, uniform cellular turgor, no chlorosis, mottling, or necrosis.",
                        "remedy": "Continue standard N-P-K fertilizer schedule, maintain optimal drip/furrow irrigation, and perform routine scout checks for early pest prevention."
                },
                "Mosaic": {
                        "title": "Sugarcane Mosaic",
                        "severity": "viral",
                        "badgeText": "Viral Infection",
                        "pathogen": "Sugarcane Mosaic Virus (SCMV)",
                        "symptoms": "Distinct patterns of alternating dark green and pale yellow/chlorotic streaks across the leaf blade, stunting in severe cases.",
                        "remedy": "Rogue and incinerate infected stools immediately. Control vector aphids (Rhopalosiphum maidis) using recommended bio-pesticides, and source certified virus-free seed cane for replanting."
                },
                "RedRot": {
                        "title": "Red Rot Disease",
                        "severity": "fungal",
                        "badgeText": "Severe Fungal Pathology",
                        "pathogen": "Colletotrichum falcatum Went",
                        "symptoms": "Dark red lesions along the leaf midrib with characteristic white centers, stalk internal reddening with sour odor, and progressive leaf withering.",
                        "remedy": "Treat seed cane setts with Carbendazim (0.1%) or hot water treatment (52°C for 30 mins) before sowing. Ensure effective soil drainage, practice 2-year crop rotation, and avoid ratooning infected fields."
                },
                "Rust": {
                        "title": "Common Sugarcane Rust",
                        "severity": "fungal",
                        "badgeText": "Fungal Pustules",
                        "pathogen": "Puccinia melanocephala",
                        "symptoms": "Small, elongated yellowish spots that enlarge into reddish-brown to orange pustules rupturing the leaf epidermis.",
                        "remedy": "Apply foliar sprays of Mancozeb (0.2%) or Propiconazole (0.1%) at initial sign of pustules. Maintain proper plant spacing to enhance airflow and lower canopy humidity."
                },
                "Yellow": {
                        "title": "Yellow Leaf Disease",
                        "severity": "viral",
                        "badgeText": "Phloem Disorder",
                        "pathogen": "Sugarcane Yellow Leaf Virus (SCYLV)",
                        "symptoms": "Intense golden-yellow midrib discoloration spreading outward into the leaf blade, premature senescence, and reduced stalk diameter.",
                        "remedy": "Manage aphid vectors (Melanaphis sacchari) with systemic insecticides. Provide balanced micronutrient feeding and replace degenerated ratoon crops with certified micropropagated (tissue-cultured) setts."
                },
                "Bacterial Blight": {
                        "title": "Cotton Bacterial Blight (Angular Leaf Spot)",
                        "severity": "bacterial",
                        "badgeText": "Xanthomonas Infection",
                        "pathogen": "Xanthomonas citri pv. malvacearum",
                        "symptoms": "Water-soaked angular leaf lesions bounded by veinlets, dark vein blight, systemic black arm stem lesions, and premature leaf shedding.",
                        "remedy": "Foliar spray of Copper Oxychloride 50 WP (2.5 g/L) combined with Streptocycline (100 mg/L). Use certified acid-delinted seeds treated with Carboxin. Avoid overhead sprinkler irrigation."
                },
                "Healthy Cotton": {
                        "title": "Healthy Cotton Foliage",
                        "severity": "healthy",
                        "badgeText": "Optimal Health",
                        "pathogen": "None (Vigorous Plant)",
                        "symptoms": "Leaves are vibrant deep green, well-expanded, devoid of lesions, curling, necrosis, or chlorotic mottling. Demonstrates robust photosynthetic capacity.",
                        "remedy": "Continue balanced N-P-K nutrient application, scheduled irrigation, and routine scouting for sucking pests (aphids, jassids, thrips)."
                },
                "Fusarium Wilt": {
                        "title": "Fusarium Wilt of Cotton",
                        "severity": "fungal",
                        "badgeText": "Vascular Pathogen",
                        "pathogen": "Fusarium oxysporum f. sp. vasinfectum",
                        "symptoms": "Initial vein clearing followed by progressive marginal chlorosis and necrosis. Leaves droop and wilt rapidly. Characteristic dark brown vascular ring discoloration visible inside the stem.",
                        "remedy": "Soil drench around root zones with Carbendazim 50 WP (1 g/L) or incorporate bio-agent Trichoderma viride (2.5 kg/ha) in farmyard manure. Practice 3-year crop rotation with non-host crops (sorghum, pearl millet)."
                },
                "Curl Virus": {
                        "title": "Cotton Leaf Curl Viral Disease (CLCuD)",
                        "severity": "viral",
                        "badgeText": "Whitefly Transmitted",
                        "pathogen": "Cotton Leaf Curl Virus (CLCuV, Geminiviridae)",
                        "symptoms": "Upward or downward cup-shaped leaf curling, thickening and greening of minor veins, development of cup-shaped foliar outgrowths (enation) on underside of leaves, and severe stunting.",
                        "remedy": "Control whitefly vectors (Bemisia tabaci) using systemic insecticides like Diafenthiuron 50 WP (1.25 g/L) or Acetamiprid 20 SP (0.2 g/L). Apply neem seed kernel extract (NSKE 5%). Rogue out and incinerate infected plants."
                },
                "Soybean_Healthy": {
                        "title": "Healthy Soybean Foliage",
                        "severity": "healthy",
                        "badgeText": "Optimal Foliage",
                        "pathogen": "None (Healthy Tissue)",
                        "symptoms": "Trifoliolate leaves are vibrant deep green, well-expanded, pliable, and free from chlorosis, necrotic spotting, mosaic mottling, pustules, or chewing damage.",
                        "remedy": "Maintain recommended N-P-K-S balanced fertilization (20:60:40:20 kg/ha). Schedule timely irrigation during flowering and pod development stages."
                },
                "Soybean_Rust": {
                        "title": "Soybean Rust",
                        "severity": "fungal",
                        "badgeText": "Fungal Pustules",
                        "pathogen": "Phakopsora pachyrhizi",
                        "symptoms": "Tiny polygonal reddish-brown lesions with raised volcano-shaped pustules on lower leaf surfaces, leading to rapid yellowing and premature defoliation.",
                        "remedy": "Foliar spray at first appearance: Propiconazole 25% EC (1 ml/L) or Tebuconazole 25.9% EC (1.25 ml/L) or Azoxystrobin + Difenoconazole (1 ml/L)."
                },
                "Mosaic Virus": {
                        "title": "Soybean Mosaic Virus (SMV)",
                        "severity": "viral",
                        "badgeText": "Potyvirus Pathology",
                        "pathogen": "Soybean Mosaic Virus (SMV)",
                        "symptoms": "Puckered, crinkled leaves with downward cupping along margins; alternating dark green and light green mosaic mottling along leaf veins.",
                        "remedy": "Rogue and incinerate infected plants early. Control vector aphids using Thiamethoxam 25% WG (0.25 g/L) or Imidacloprid 17.8% SL (0.3 ml/L)."
                },
                "Septoria Brown Spot": {
                        "title": "Septoria Brown Spot",
                        "severity": "fungal",
                        "badgeText": "Fungal Lesions",
                        "pathogen": "Septoria glycines",
                        "symptoms": "Irregular dark brown angular spots with chlorotic yellow halos on lower canopy leaves, coalescing and moving upward through the canopy.",
                        "remedy": "Apply Pyraclostrobin (0.5 ml/L) or Mancozeb 75% WP (2.5 g/L) or Carbendazim 50% WP (1 g/L) at R1-R3 stages if disease reaches mid-canopy."
                },
                "Frogeye Leaf Spot": {
                        "title": "Frogeye Leaf Spot",
                        "severity": "fungal",
                        "badgeText": "Foliar Ascomycete",
                        "pathogen": "Cercospora sojina",
                        "symptoms": "Circular to angular spots with light gray/tan centers and distinct dark reddish-brown to purple margins on upper leaf surfaces.",
                        "remedy": "Foliar spray of Tebuconazole 25.9% EC (1.25 ml/L) or Pyraclostrobin 20% WG (1 g/L) or Carbendazim + Mancozeb (2 g/L) from R1 to R3 stage."
                },
                "Caterpillar/Semilooper Pest Attack": {
                        "title": "Caterpillar & Semilooper Pest Attack",
                        "severity": "bacterial",
                        "badgeText": "Lepidopteran Pest Infestation",
                        "pathogen": "Chrysodeixis acuta / Spodoptera litura",
                        "symptoms": "Defoliation, skeletonized lace-like leaves with only veins remaining, chewed flowers, pods with bore holes, and fecal droppings.",
                        "remedy": "Spray Chlorantraniliprole 18.5% SC (0.3 ml/L) or Flubendiamide 39.35% SC (0.3 ml/L) or Emamectin Benzoate 5% SG (0.4 g/L). Bio-control: Bt @ 1.5 kg/ha."
                }
        },
        "guide": {
                "badge": "Crop Pathology Reference",
                "title": "Crop Pathology & Disease Reference Guide",
                "subtitle": "Verified botanical and agronomic guidelines for recognized crop classes across the PhytoMedic multi-crop diagnostic platform.",
                "labelMaintenance": "Maintenance:",
                "labelManagement": "Management:",
                "healthy": {
                        "title": "Healthy Cane",
                        "desc": "Vibrant, deep-green foliage without lesions, mottling, or chlorosis. Demonstrates optimal photosynthesis and cellular turgor.",
                        "action": "Maintain balanced N-P-K fertilization, regular drip irrigation, and routine weed control."
                },
                "mosaic": {
                        "title": "Mosaic Disease",
                        "desc": "Caused by Sugarcane Mosaic Virus (SCMV). Features alternating light green/chlorotic patches contrasting with normal dark green leaf lamina.",
                        "action": "Use certified disease-free seed cane, eliminate vector aphids (Rhopalosiphum maidis), and rogue infected stools."
                },
                "redrot": {
                        "title": "Red Rot",
                        "desc": "Severe fungal disease caused by Colletotrichum falcatum. Characterized by blood-red midrib lesions, internal stalk reddening, and leaf desiccation.",
                        "action": "Fungicidal sett treatment with Carbendazim, plant resistant varieties (e.g. Co 0238), improve field drainage."
                },
                "rust": {
                        "title": "Common Rust",
                        "desc": "Fungal infestation caused by Puccinia melanocephala. Displays elongated yellow-brown to orange pustules on upper and lower leaf surfaces.",
                        "action": "Foliar spray of Mancozeb (0.2%) or Propiconazole at early onset; optimize plant spacing to reduce microclimate humidity."
                },
                "yellow": {
                        "title": "Yellow Leaf Disease",
                        "desc": "Associated with Sugarcane Yellow Leaf Virus (SCYLV) and phytoplasmas. Shows intense yellowing of the leaf midrib spreading outwards to the blade.",
                        "action": "Vector aphid control with Imidacloprid, balanced micronutrient nutrition, and certified tissue-cultured planting materials."
                },
                "cottonBacterial": {
                        "title": "Cotton Bacterial Blight",
                        "desc": "Caused by Xanthomonas citri pv. malvacearum. Features angular water-soaked leaf spots, black arm stem lesions, and premature defoliation.",
                        "action": "Spray Copper Oxychloride (50 WP @ 2.5 g/L) + Streptocycline (100 mg/L); use acid-delinted certified seeds."
                },
                "cottonHealthy": {
                        "title": "Healthy Cotton Foliage",
                        "desc": "Vigorous, deep-green cotton canopy free from lesions, wilting, curling, or insect-transmitted chlorosis.",
                        "action": "Maintain optimal N-P-K nutrient application, scheduled irrigation, and routine sucking pest scouting."
                },
                "cottonFusarium": {
                        "title": "Cotton Fusarium Wilt",
                        "desc": "Soil-borne vascular wilt caused by Fusarium oxysporum f. sp. vasinfectum. Causes marginal yellowing, sudden foliage wilting, and dark vascular ring discoloration inside stems.",
                        "action": "Soil drenching with Carbendazim (0.1%) or Trichoderma viride bio-fungicide; implement 3-year crop rotation."
                },
                "cottonCurl": {
                        "title": "Cotton Leaf Curl Virus",
                        "desc": "Viral pathology transmitted by whiteflies (Bemisia tabaci). Symptoms include severe upward/downward leaf curling, thickened veins, enations, and stunted plant vigor.",
                        "action": "Control whitefly vectors with Diafenthiuron or Acetamiprid, apply neem extract (NSKE 5%), and rogue out infected plants."
                },
                "soybeanHealthy": {
                        "title": "Healthy Soybean",
                        "desc": "Vigorous green foliage with active nodulation and high photosynthetic efficiency, completely free from lesions or defoliation.",
                        "action": "Maintain balanced N-P-K-S nutrition, timely irrigation at flowering/podding, and weekly crop scouting."
                },
                "soybeanRust": {
                        "title": "Soybean Rust",
                        "desc": "Severe fungal disease caused by Phakopsora pachyrhizi. Creates raised reddish-brown pustules on leaf undersides, triggering massive defoliation.",
                        "action": "Foliar spray of Propiconazole 25% EC or Tebuconazole at first sign; cultivate rust-tolerant varieties."
                },
                "soybeanMosaic": {
                        "title": "Soybean Mosaic Virus",
                        "desc": "Seed-borne and aphid-vectored Potyvirus causing rugosity, downward leaf rolling, vein mottling, and seed hilum discoloration.",
                        "action": "Plant certified virus-free seed, install yellow sticky traps, and control vector aphids with Imidacloprid."
                },
                "soybeanSeptoria": {
                        "title": "Septoria Brown Spot",
                        "desc": "Warm-weather fungal pathology caused by Septoria glycines. Displays angular chocolate-brown spots moving upward from lower leaves.",
                        "action": "Foliar Mancozeb or Pyraclostrobin at R1-R3, 2-year crop rotation, and deep residue incorporation."
                },
                "soybeanFrogeye": {
                        "title": "Frogeye Leaf Spot",
                        "desc": "Fungal disease caused by Cercospora sojina. Characterized by eye-like spots with gray centers and prominent reddish-purple borders.",
                        "action": "Spray strobilurin or triazole fungicides at pod development; practice seed treatment with Carboxin + Thiram."
                },
                "soybeanPest": {
                        "title": "Caterpillar & Semilooper Pest Attack",
                        "desc": "Chewing lepidopteran larvae (Chrysodeixis acuta, Spodoptera litura) that skeletonize leaves and bore into developing pods.",
                        "action": "Spray Chlorantraniliprole (0.3 ml/L) or Emamectin Benzoate (0.4 g/L); install pheromone traps and bird perches."
                }
        },
        "rejection": {
                "badge": "Validation Filter: Non-Sugarcane Leaf",
                "badgeSugarcane": "Validation Filter: Non-Sugarcane Leaf",
                "badgeCotton": "Validation Filter: Non-Cotton Leaf",
                "badgeSoybean": "Validation Filter: Non-Soybean Leaf",
                "title": "Image Rejected by Validation Filter",
                "notSugarcane": "The uploaded image was not recognized as a Sugarcane leaf. Please upload a clear photo of a Sugarcane leaf.",
                "notCotton": "The uploaded image was not recognized as a Cotton leaf. Please upload a clear photo of a Cotton leaf.",
                "notSoybean": "The uploaded image was not recognized as a Soybean leaf. Please upload a clear photo of a Soybean leaf.",
                "poorQuality": "The uploaded image is too blurry or low quality. Please capture a well-focused photo.",
                "lowResolution": "Image resolution is too low. Please upload a higher resolution photo.",
                "underexposed": "Image is too dark / underexposed. Please capture a well-lit photo.",
                "overexposed": "Image is washed out / overexposed. Please capture a balanced photo.",
                "action": "Please upload a genuine sugarcane leaf photo or test with our sample images below.",
                "actionSugarcane": "Please upload a genuine sugarcane leaf photo or test with our sample images below.",
                "actionCotton": "Please upload a genuine cotton leaf photo or test with our sample images below.",
                "actionSoybean": "Please upload a genuine soybean leaf photo or test with our sample images below."
        },
        "errors": {
                "generic": "An error occurred during diagnosis.",
                "invalidFileType": "Invalid file type. Please upload a standard leaf photo (JPG, PNG, WebP).",
                "sampleLoadFailed": "Unable to load sample image: ",
                "diagnosisFailed": "Diagnosis failed: ",
                "emptyFile": "Uploaded file is empty (0 bytes)."
        },
        "footer": {
                "tagline": "AI-Powered Precision Agronomic Pathology Detection",
                "model": "Model: Option A Hybrid (DenseNet121 + 2-Token Transformer)",
                "backend": "Backend: FastAPI / PyTorch CPU Engine"
        }
},
        mr: {
        "app": {
                "title": "PhytoMedic - एआय वनस्पती आरोग्य निदान प्रणाली",
                "tagline": "एआय वनस्पती आरोग्य निदान प्रणाली",
                "heroBadge": "हायब्रिड CNN + ट्रान्सफॉर्मर तंत्रज्ञान",
                "heroTitle": "अचूक कृत्रिम बुद्धिमत्तेसह (AI) <span class=\"gradient-text\">पिकांच्या रोगांचे त्वरित निदान</span>",
                "heroSubtitle": "पानाचा फोटो अपलोड करून त्वरित वनस्पती रोगांचे निदान करा, बहु-वर्ग संभाव्यता वितरण तपासा आणि कृषी तज्ज्ञांचे योग्य व्यवस्थापन मार्गदर्शन मिळवा."
        },
        "nav": {
                "diagnose": "रोग निदान",
                "crops": "पिके",
                "guide": "रोग मार्गदर्शिका"
        },
        "status": {
                "checking": "एपीआय तपासत आहे...",
                "ready": "एपीआय तयार (ऑप्शन A मॉडेल सक्रिय)",
                "disconnected": "एपीआय डिस्कनेक्ट झाले",
                "error": "सर्व्हर त्रुटी"
        },
        "cropsSection": {
                "badge": "पीक निवड",
                "title": "लक्षित पीक निवडा",
                "subtitle": "विशिष्ट न्यूरल निदान मॉडेल सक्रिय करण्यासाठी पिकाचा प्रकार निवडा.",
                "activeModel": "सक्रिय मॉडेल",
                "roadmap": "लवकरच येत आहे",
                "sugarcane": {
                        "name": "ऊस",
                        "scientific": "Saccharum officinarum",
                        "classes": "५ रोग वर्ग",
                        "accuracy": "९८.६८% चाचणी अचूकता",
                        "selected": "निदानासाठी निवडलेले"
                },
                "cotton": {
                        "name": "कापूस",
                        "scientific": "Gossypium hirsutum",
                        "classes": "४ रोग वर्ग",
                        "accuracy": "ट्रान्सफर लर्निंग मॉडेल",
                        "selected": "निदानासाठी निवडलेले",
                        "diseases": "जिवाणू करपा, मर रोग, चुरडा-मुरडा (कुरतडणे)",
                        "activeModel": "सक्रिय मॉडेल"
                },
                "soybean": {
                        "name": "सोयाबीन",
                        "scientific": "Glycine max",
                        "classes": "६ रोग वर्ग",
                        "accuracy": "ट्रान्सफर लर्निंग मॉडेल",
                        "selected": "निदानासाठी निवडलेले",
                        "diseases": "तांबेरा, मोझॅक, सेप्टोरिया, फ्रॉग आय, अळी प्रादुर्भाव",
                        "activeModel": "सक्रिय मॉडेल"
                }
        },
        "workspace": {
                "badge": "रोग निदान केंद्र",
                "title": "ऊस पान आरोग्य विश्लेषण",
                "titleSugarcane": "ऊस पान आरोग्य विश्लेषण",
                "titleCotton": "कापूस पान आरोग्य विश्लेषण",
                "titleSoybean": "सोयाबीन पान आरोग्य विश्लेषण",
                "subtitle": "निरोगी पान किंवा मोझॅक, लाल कुज (रेड रॉट), तांबेरा, किंवा पिवळा रोग ओळखण्यासाठी उसाच्या पानाचा फोटो द्या.",
                "subtitleSugarcane": "निरोगी पान किंवा मोझॅक, लाल कुज (रेड रॉट), तांबेरा, किंवा पिवळा रोग ओळखण्यासाठी उसाच्या पानाचा फोटो द्या.",
                "subtitleCotton": "निरोगी पान किंवा जिवाणू करपा, फ्युसॅरियम मर, किंवा चुरडा-मुरडा (लीफ कर्ल) ओळखण्यासाठी कापसाच्या पानाचा फोटो द्या.",
                "subtitleSoybean": "निरोगी पीक किंवा तांबेरा, मोझॅक विषाणू, सेप्टोरिया करपा, फ्रॉग आय ठिपके, किंवा अळी प्रादुर्भाव ओळखण्यासाठी सोयाबीनच्या पानाचा फोटो द्या.",
                "inputTitle": "पानाचा फोटो इनपुट",
                "step1": "पायरी १ / २",
                "step2": "पायरी २ / २",
                "dropHeading": "पानाचा फोटो येथे ड्रॅग आणि ड्रॉप करा",
                "or": "किंवा",
                "browse": "फाईल निवडा",
                "supportedFormats": "समर्थित स्वरूप: JPG, JPEG, PNG, WebP (कमाल १५MB)",
                "removeImage": "फोटो काढा",
                "quickTest": "खऱ्या नमुन्यांसह त्वरित चाचणी:",
                "detectBtn": "रोग ओळखा",
                "resetBtn": "रीसेट करा",
                "outputTitle": "निदान निकाल"
        },
        "placeholder": {
                "title": "पानाच्या फोटोची प्रतीक्षा आहे",
                "desc": "डाव्या बाजूला उसाच्या पानाचा फोटो अपलोड करा आणि ऑप्शन A हायब्रिड मॉडेलद्वारे तपासणी करण्यासाठी <strong>'रोग ओळखा'</strong> वर क्लिक करा.",
                "descSugarcane": "डाव्या बाजूला उसाच्या पानाचा फोटो अपलोड करा आणि ऑप्शन A हायब्रिड मॉडेलद्वारे तपासणी करण्यासाठी <strong>'रोग ओळखा'</strong> वर क्लिक करा.",
                "descCotton": "डाव्या बाजूला कापसाच्या पानाचा फोटो अपलोड करा आणि डेन्सनेट१२१ मॉडेलद्वारे तपासणी करण्यासाठी <strong>'रोग ओळखा'</strong> वर क्लिक करा.",
                "descSoybean": "डाव्या बाजूला सोयाबीनच्या पानाचा फोटो अपलोड करा आणि डेन्सनेट१२१ मॉडेलद्वारे तपासणी करण्यासाठी <strong>'रोग ओळखा'</strong> वर क्लिक करा.",
                "spec": "डेन्सनेट१२१ + २-टोकन ट्रान्सफॉर्मर | ११५२-D फ्युजन",
                "specSugarcane": "डेन्सनेट१२१ + २-टोकन ट्रान्सफॉर्मर | ११५२-D फ्युजन",
                "specCotton": "डेन्सनेट१२१ डीप न्यूरल नेटवर्क | ४ रोग वर्ग",
                "specSoybean": "डेन्सनेट१२१ डीप न्यूरल नेटवर्क | ६ रोग वर्ग"
        },
        "loading": {
                "title": "पानाच्या लक्षणांचे विश्लेषण सुरू आहे...",
                "step1": "१०२४-D CNN वैशिष्ट्ये काढणे",
                "step2": "२-टोकन ट्रान्सफॉर्मर सेल्फ-अटेंशन",
                "step3": "११५२-D फ्युजन वर्गीकरण"
        },
        "result": {
                "cropIndicator": "ऊस पीक",
                "cropIndicatorSugarcane": "ऊस पीक",
                "cropIndicatorCotton": "कापूस पीक",
                "cropIndicatorSoybean": "सोयाबीन पीक",
                "confidenceLabel": "विश्वास पातळी",
                "probHeading": "रोग वर्ग संभाव्यता वितरण",
                "advisoryHeading": "रोग सारांश आणि कृषी तज्ज्ञ सल्ला",
                "labelPathogen": "रोगकारक (पॅथोजेन):",
                "labelSymptoms": "लक्षणे:",
                "labelAction": "शिफारस केलेली उपाययोजना:",
                "lowConfidenceWarning": "रोगाची ओळख निश्चित नाही (कमी विश्वास पातळी). कृपया अधिक अचूकतेसाठी पानाचा अधिक स्पष्ट व स्वच्छ फोटो अपलोड करा."
        },
        "diseaseNames": {
                "Healthy": "निरोगी ऊस",
                "Mosaic": "ऊस मोझॅक रोग",
                "RedRot": "लाल कुज रोग (रेड रॉट)",
                "Rust": "तांबेरा रोग",
                "Yellow": "पिवळा पान रोग",
                "Healthy Soybean": "निरोगी सोयाबीन",
                "Soybean_Healthy": "निरोगी सोयाबीन",
                "Soybean_Rust": "सोयाबीन तांबेरा",
                "Mosaic Virus": "सोयाबीन मोझॅक (विषाणूजन्य रोग)",
                "Septoria Brown Spot": "सेप्टोरिया तपकिरी करपा",
                "Frogeye Leaf Spot": "फ्रॉग आय (बेडूक डोळा) ठिपके",
                "Caterpillar/Semilooper Pest Attack": "उंट अळी व लष्करी अळी प्रादुर्भाव",
                "Healthy Cotton": "निरोगी कापूस",
                "Cotton_Healthy": "निरोगी कापूस",
                "Bacterial Blight": "जिवाणूजन्य करपा (बॅक्टेरियल बिलाईट)",
                "Fusarium Wilt": "फ्युसेरियम मर रोग",
                "Curl Virus": "कापूस चुरडा-मुरडा (लीफ कर्ल व्हायरस)"
        },
        "sampleChips": {
                "redrot": "तांबेरा (रेड रॉट)",
                "mosaic": "मोझॅक (केवडा)",
                "rust": "तांबेरा (रस्ट)",
                "yellow": "पिवळा पान रोग",
                "healthy": "निरोगी ऊस",
                "document": "ऊस नसलेला (कागदपत्र)",
                "cotton_bacterial": "जिवाणूजन्य करपा",
                "cotton_healthy": "निरोगी कापूस",
                "cotton_fusarium": "फ्युसेरियम मर रोग",
                "cotton_curl": "चुरडा-मुरडा (कर्ल व्हायरस)",
                "soybean_healthy": "निरोगी सोयाबीन",
                "soybean_rust": "सोयाबीन तांबेरा",
                "soybean_mosaic": "मोझॅक विषाणू",
                "soybean_septoria": "सेप्टोरिया करपा",
                "soybean_frogeye": "फ्रॉग आय ठिपके",
                "soybean_pest": "अळी प्रादुर्भाव"
        },
        "advisory": {
                "Healthy": {
                        "title": "निरोगी ऊस",
                        "severity": "healthy",
                        "badgeText": "उत्कृष्ट पाने",
                        "pathogen": "काही नाही (निरोगी पीक)",
                        "symptoms": "पानांचा नैसर्गिक गर्द हिरवा रंग, संपूर्ण पेशींची उत्तम वाढ, कोणताही पिवळेपणा, डाग किंवा रोग नाही.",
                        "remedy": "शिफारशीनुसार N-P-K (नत्र, स्फुरद, पालाश) खतांचा योग्य वापर चालू ठेवा, ठिबक किंवा योग्य पाणी व्यवस्थापन करा आणि नियमित तण नियंत्रण ठेवा."
                },
                "Mosaic": {
                        "title": "ऊस मोझॅक रोग",
                        "severity": "viral",
                        "badgeText": "विषाणूजन्य रोग",
                        "pathogen": "शुगरकेन मोझॅक व्हायरस (SCMV)",
                        "symptoms": "पात्यावर गर्द हिरवे व फिकट पिवळे/क्लोरोटिक पट्टे आलटून-पालटून दिसतात, रोगाच्या तीव्रतेत उसाची वाढ खुंटते.",
                        "remedy": "रोगट फुटवे त्वरित उपटून नष्ट (जाळून) करा. मावा कीटकांचे (Rhopalosiphum maidis) नियंत्रण करा आणि लागवडीसाठी रोगमुक्त प्रमाणित बेणे वापरा."
                },
                "RedRot": {
                        "title": "लाल कुज रोग (रेड रॉट)",
                        "severity": "fungal",
                        "badgeText": "तीव्र बुरशीजन्य रोग",
                        "pathogen": "कॉलेटोट्रिकम फॅल्केटम (Colletotrichum falcatum Went)",
                        "symptoms": "पानाच्या मुख्य शिरेवर (मध्य शिरेवर) लांबट लाल डाग पडतात ज्यांचे मध्य पांढरे असते, कांड्या आतून लाल होतात आणि आंबट वास येतो, पाने वाळतात.",
                        "remedy": "लागवडीपूर्वी बेण्यास कार्बेन्डाझिम (०.१%) किंवा उष्णजल प्रक्रिया (५२°C वर ३० मिनिटे) द्या. शेतात पाणी साचू देऊ नका (उत्तम निचरा ठेवा), २ वर्षांचे पीक फेरपालट करा आणि रोगट उसाचे खोडवे घेऊ नका."
                },
                "Rust": {
                        "title": "तांबेरा रोग",
                        "severity": "fungal",
                        "badgeText": "बुरशीजन्य प्रादुर्भाव",
                        "pathogen": "पक्सिनिया मेलॅनोसेफाला (Puccinia melanocephala)",
                        "symptoms": "पानांवर लहान, लांबट पिवळसर ठिपके येतात, जे नंतर लालसर-तपकिरी किंवा नारंगी रंगाच्या फोडांमध्ये (पुस्ट्युल्स) बदलतात.",
                        "remedy": "तांबेरा दिसू लागताच मँकोझेब (०.२%) किंवा प्रोपिकोनाझोल (०.१%) ची फवारणी करा. हवा खेळती राहण्यासाठी योग्य लागवड अंतर ठेवा."
                },
                "Yellow": {
                        "title": "पिवळा पान रोग",
                        "severity": "viral",
                        "badgeText": "अन्ननलिका (फ्लोएम) विकार",
                        "pathogen": "शुगरकेन यलो लीफ व्हायरस (SCYLV)",
                        "symptoms": "पानाच्या मधल्या शिरेचा भाग गडद पिवळा होतो आणि हा पिवळेपणा संपूर्ण पात्यावर पसरतो, पाने वेळेपूर्वी सुकतात आणि उसाचे वजन/जाडी घटते.",
                        "remedy": "इमिडाक्लोप्रिड द्वारे मावा कीटकांचे (Melanaphis sacchari) नियंत्रण करा. संतुलित सूक्ष्म अन्नद्रव्यांचा वापर करा आणि ऊती संवर्धित (टिशू कल्चर) रोगमुक्त प्रमाणित बेणे वापरा."
                },
                "Bacterial Blight": {
                        "title": "कापूस जिवाणू करपा (अँगुलर लीफ स्पॉट / काळा चट्टा)",
                        "severity": "bacterial",
                        "badgeText": "जिवाणू संसर्ग",
                        "pathogen": "झँथोमोनास सिट्री पीव्ही. माल्व्हासीरम (Xanthomonas citri pv. malvacearum)",
                        "symptoms": "पानांवर शिरांनी बांधलेले पाणीदार, कोनीय ठिपके तयार होतात, जे नंतर तपकिरी-काळे पडतात; देठ आणि फांद्यांवर काळा चट्टा पडतो आणि पाने गळतात.",
                        "remedy": "कॉपर ऑक्सिक्लोराईड ५० WP (२.५ ग्रॅम/लिटर) + स्ट्रेप्टोसायक्लिन (१०० मिग्रॅ/लिटर) यांची फवारणी करावी. प्रमाणित व ॲसिड डेलिन्टेड बियाणे वापरावे."
                },
                "Healthy Cotton": {
                        "title": "निरोगी कापूस पान",
                        "severity": "healthy",
                        "badgeText": "उत्कृष्ट आरोग्य",
                        "pathogen": "काहीही नाही (निरोगी पीक)",
                        "symptoms": "पाने टवटवीत, गर्द हिरवी, सुरकुत्या किंवा डागरहित असतात. प्रकाशसंश्लेषण आणि बोंडांची वाढ उत्तम होते.",
                        "remedy": "संतुलित N-P-K खत व्यवस्थापन ठेवा, योग्य वेळी पाणी व्यवस्थापन करा आणि रसशोषक किडींचे (मावा, तुडतुडे, फुलकिडे) नियमित निरीक्षण करा."
                },
                "Fusarium Wilt": {
                        "title": "कापूस फ्युसॅरियम मर रोग",
                        "severity": "fungal",
                        "badgeText": "जमीनजन्य बुरशी",
                        "pathogen": "फ्युसॅरियम ऑक्सिस्पोरम एफ. एसपी. व्हॅसिन्फेक्टम",
                        "symptoms": "पानांच्या कडा पिवळ्या पडून वाळणे, झाड अचानक कोमेजणे आणि खोड कापल्यास आतील वाहिन्यांमध्ये काळे-तपकिरी डाग दिसणे.",
                        "remedy": "कार्बेन्डाझिम ५० WP (१ ग्रॅम/लिटर) ने आळवणी करावी किंवा ट्रायकोडर्मा व्हिरिडी (२.५ किलो/हेक्टर शेणखतात मिसळून) जमिनीत द्यावे. ज्वारी किंवा बाजरी सोबत पीक फेरपालट करावी."
                },
                "Curl Virus": {
                        "title": "कापूस चुरडा-मुरडा / पाने कुरतडणे विषाणू रोग (CLCuD)",
                        "severity": "viral",
                        "badgeText": "पांढऱ्या माशीद्वारे प्रसार",
                        "pathogen": "कॉटन लीफ कर्ल व्हायरस (CLCuV)",
                        "symptoms": "पाने वरच्या किंवा खालच्या बाजूने वाटीसारखी वळणे, शिरा जाड आणि गडद हिरव्या होणे, पानाच्या खालील बाजूस पानावरील वाढ (एनेशन) तयार होणे आणि झाडाची वाढ खुंटणे.",
                        "remedy": "पांढऱ्या माशीचे नियंत्रण करण्यासाठी डायफेंथिउरॉन ५० WP (१.२५ ग्रॅम/लिटर) किंवा ॲसिटामिप्रिड २० SP (०.२ ग्रॅम/लिटर) फवारावे. निंबोळी अर्क (NSKE ५%) वापरावा. सुरुवातीची रोगट झाडे नष्ट करावीत."
                },
                "Soybean_Healthy": {
                        "title": "निरोगी सोयाबीन पीक",
                        "severity": "healthy",
                        "badgeText": "उत्कृष्ट आरोग्य",
                        "pathogen": "काहीही नाही (निरोगी पीक)",
                        "symptoms": "पाने गर्द हिरवी, पूर्ण पसरलेली, लवचिक आणि पिवळेपणा, डाग किंवा किडींच्या नुकसानीपासून पूर्णपणे मुक्त असतात.",
                        "remedy": "माती परीक्षणानुसार संतुलित खतांचा वापर करा (नत्र-स्फुरद-पालाश-गंधक २०:६०:४०:२० किलो/हेक्टर). फुले व शेंगा भरण्याच्या अवस्थेत वेळेवर पाणी द्या."
                },
                "Soybean_Rust": {
                        "title": "सोयाबीन तांबेरा रोग",
                        "severity": "fungal",
                        "badgeText": "बुरशीजन्य फोड (पुस्ट्युल्स)",
                        "pathogen": "फॅकोस्पोरा पॅचिरायझी (Phakopsora pachyrhizi)",
                        "symptoms": "पानांच्या खालच्या बाजूवर सुरुवातीला बारीक तपकिरी ठिपके दिसतात, नंतर ते उंचावलेल्या फोडांमध्ये बदलतात ज्यातून तांबूस भुकटी बाहेर पडते आणि पाने अकाली गळतात.",
                        "remedy": "रोगाची लक्षणे दिसताच प्रोपिकोनाझोल २५% ईसी (१ मिली/लिटर) किंवा टेब्युकोनाझोल २५.९% ईसी (१.२५ मिली/लिटर) किंवा ॲझॉक्सीस्ट्रोबिन + डायफेनोकोनाझोल (१ मिली/लिटर) फवारावे."
                },
                "Mosaic Virus": {
                        "title": "सोयाबीन मोझॅक (विषाणूजन्य रोग)",
                        "severity": "viral",
                        "badgeText": "विषाणू संसर्ग",
                        "pathogen": "सोयाबीन मोझॅक व्हायरस (SMV)",
                        "symptoms": "पाने आकसतात, सुरकुततात आणि कडा खालच्या बाजूला वळतात. पानांच्या शिरांजवळ फिकट व गडद हिरव्या रंगाचे चट्टे (मोझॅक नक्षी) दिसतात.",
                        "remedy": "रोगट झाडे त्वरित उपटून नष्ट करा. मावा किडीचा प्रादुर्भाव रोखण्यासाठी थायामेथॉक्झाम २५% डब्ल्यूजी (०.२५ ग्रॅम/लिटर) किंवा इमिडाक्लोप्रिड १७.८% एसएल (०.३ मिली/लिटर) फवारावे."
                },
                "Septoria Brown Spot": {
                        "title": "सेप्टोरिया तपकिरी करपा",
                        "severity": "fungal",
                        "badgeText": "बुरशीजन्य चट्टे",
                        "pathogen": "सेप्टोरिया ग्लायसिन्स (Septoria glycines)",
                        "symptoms": "खालच्या पानांवर लहान, अनियमित व कोनीय गर्द तपकिरी डाग पडतात. हे डाग एकत्र येऊन पाने पिवळी पडतात आणि अकाली गळतात.",
                        "remedy": "मँकोझेब ७५% डब्ल्यूपी (२.५ ग्रॅम/लिटर) किंवा कार्बेन्डाझिम ५०% डब्ल्यूपी (१ ग्रॅम/लिटर) किंवा पायरॅक्लोस्ट्रोबिन (१ ग्रॅम/लिटर) ची फवारणी करावी."
                },
                "Frogeye Leaf Spot": {
                        "title": "फ्रॉग आय (बेडूक डोळा) ठिपके",
                        "severity": "fungal",
                        "badgeText": "पानावरील बुरशी",
                        "pathogen": "सार्कोस्पोरा सोझिना (Cercospora sojina)",
                        "symptoms": "पानांवर पांढुरका मध्यभाग आणि जांभळट-लाल कडा असलेले गोलाकार डाग पडतात, ज्यामुळे पाने छिद्रयुक्त होतात.",
                        "remedy": "शेंगा भरण्याच्या अवस्थेत टेब्युकोनाझोल २५.९% ईसी (१.२५ मिली/लिटर) किंवा कार्बेन्डाझिम १२% + मँकोझेब ६३% डब्ल्यूपी (२ ग्रॅम/लिटर) फवारावे."
                },
                "Caterpillar/Semilooper Pest Attack": {
                        "title": "उंट अळी व लष्करी अळी प्रादुर्भाव",
                        "severity": "bacterial",
                        "badgeText": "कीटक प्रादुर्भाव",
                        "pathogen": "क्रायसोडिक्सिस अक्युटा / स्पोडोप्टेरा लिट्युरा",
                        "symptoms": "पाने चावून खाल्ली जातात, फक्त शिरा शिल्लक राहतात (जाळीदार पाने). शेंगांना छिद्रे पडतात आणि पानांवर अळ्यांची विष्ठा दिसते.",
                        "remedy": "क्लोरँट्रानिलीप्रोल १८.५% एससी (०.३ मिली/लिटर) किंवा इमामेक्टिन बेन्झोएट ५% एसजी (०.४ ग्रॅम/लिटर) किंवा फ्लुबेन्डिअमाइड फवारावे. जैविक नियंत्रणासाठी बीटी पावडर वापरावी."
                }
        },
        "guide": {
                "badge": "पीक रोग संदर्भ",
                "title": "पीक रोग व व्यवस्थापन संदर्भ मार्गदर्शिका",
                "subtitle": "फायटोमेडिक बहु-पीक निदान प्रणालीद्वारे ओळखल्या जाणाऱ्या रोगांविषयीची पडताळणी केलेली शास्त्रीय माहिती व व्यवस्थापन.",
                "labelMaintenance": "देखभाल:",
                "labelManagement": "व्यवस्थापन:",
                "healthy": {
                        "title": "निरोगी ऊस",
                        "desc": "पानांवर कोणत्याही प्रकारचा पिवळेपणा, डाग किंवा चट्टे नसलेली गर्द हिरवीगार पाने. उत्तम प्रकाशसंश्लेषण आणि निरोगी पेशींची लक्षणे.",
                        "action": "संतुलित N-P-K (नत्र, स्फुरद, पालाश) खतांचा वापर, नियमित ठिबक सिंचन आणि नियमित तण नियंत्रण चालू ठेवा."
                },
                "mosaic": {
                        "title": "मोझॅक रोग",
                        "desc": "शुगरकेन मोझॅक व्हायरस (SCMV) मुळे होणारा विषाणूजन्य रोग. पात्यावर गर्द हिरव्या आणि फिकट पिवळसर पट्ट्यांचे जाळे दिसते.",
                        "action": "प्रमाणित रोगमुक्त बेणे वापरा, मावा कीटकांचा (Rhopalosiphum maidis) बंदोबस्त करा आणि रोगट झाडे उपटून नष्ट करा."
                },
                "redrot": {
                        "title": "लाल कुज रोग (रेड रॉट)",
                        "desc": "कॉलेटोट्रिकम फॅल्केटम बुरशीमुळे होणारा अत्यंत घातक रोग. पानाच्या मध्य शिरेवर लाल चट्टे, उसाच्या आतील भागाचा लाल रंग व आंबट वास आणि पाने सुकणे ही मुख्य लक्षणे आहेत.",
                        "action": "लागवडीपूर्वी बेण्यास कार्बेन्डाझिमची बुरशीनाशक प्रक्रिया करा, रोगप्रतिकारक जाती लावा आणि शेतात चांगला निचरा ठेवा."
                },
                "rust": {
                        "title": "तांबेरा रोग",
                        "desc": "पक्सिनिया मेलॅनोसेफाला बुरशीमुळे होणारा प्रादुर्भाव. पानाच्या दोन्ही बाजूंना लांबट पिवळसर-तपकिरी ते नारंगी रंगाचे फोड (पुस्ट्युल्स) दिसतात.",
                        "action": "रोगाच्या सुरुवातीला मँकोझेब (०.२%) किंवा प्रोपिकोनाझोलची फवारणी करा; आर्द्रता कमी करण्यासाठी लागवडीमध्ये योग्य अंतर ठेवा."
                },
                "yellow": {
                        "title": "पिवळा पान रोग",
                        "desc": "शुगरकेन यलो लीफ व्हायरस (SCYLV) मुळे होणारा रोग. पानाच्या मधल्या शिरेपासून सुरू होणारा गडद पिवळेपणा हळूहळू संपूर्ण पात्यावर पसरतो.",
                        "action": "इमिडाक्लोप्रिडने मावा किडीचे नियंत्रण करा, संतुलित सूक्ष्म अन्नद्रव्ये द्या आणि प्रमाणित टिशू कल्चर बेणे वापरा."
                },
                "cottonBacterial": {
                        "title": "कापूस जिवाणू करपा (अँगुलर लीफ स्पॉट)",
                        "desc": "झँथोमोनास सिट्री जिवाणूमुळे होतो. पानांवर शिरांनी बांधलेले पाणीदार कोनीय ठिपके, देठ व फांद्यांवर काळा चट्टा आणि अकाली पानगळ होते.",
                        "action": "कॉपर ऑक्सिक्लोराईड (२.५ ग्रॅम/लिटर) + स्ट्रेप्टोसायक्लिन (१०० मिग्रॅ/लिटर) फवारावे; प्रमाणित ॲसिड डेलिन्टेड बियाणे वापरावे."
                },
                "cottonHealthy": {
                        "title": "निरोगी कापूस पीक",
                        "desc": "कोणत्याही रोगाची किंवा किडीची लक्षणे नसलेली टवटवीत, गर्द हिरवीगार पाने. उत्तम प्रकाशसंश्लेषण आणि बोंडांचा सशक्त विकास.",
                        "action": "संतुलित खत व्यवस्थापन, योग्य सिंचन आणि रसशोषक किडींचे नियमित निरीक्षण चालू ठेवावे."
                },
                "cottonFusarium": {
                        "title": "कापूस फ्युसॅरियम मर रोग",
                        "desc": "फ्युसॅरियम ऑक्सिस्पोरम बुरशीमुळे होणारा जमीनजन्य रोग. पानांच्या कडा पिवळ्या पडतात, झाड अचानक कोमेजते आणि खोडात काळ्या वाहिन्या दिसतात.",
                        "action": "कार्बेन्डाझिम (०.१%) किंवा ट्रायकोडर्मा व्हिरिडी बुरशीनाशकाची आळवणी करावी; ज्वारी किंवा बाजरी सोबत ३ वर्षे पीक फेरपालट करावी."
                },
                "cottonCurl": {
                        "title": "कापूस चुरडा-मुरडा (लीफ कर्ल व्हायरस)",
                        "desc": "पांढऱ्या माशीद्वारे पसरणारा विषाणूजन्य रोग. पाने वरच्या किंवा खालच्या बाजूने वाटीसारखी वळतात, शिरा जाड होतात आणि झाडाची वाढ खुंटते.",
                        "action": "डायफेंथिउरॉन किंवा ॲसिटामिप्रिडने पांढऱ्या माशीचे नियंत्रण करा; ५% निंबोळी अर्क फवारा आणि रोगट झाडे उपटून नष्ट करा."
                },
                "soybeanHealthy": {
                        "title": "निरोगी सोयाबीन",
                        "desc": "जोमदार वाढ, उत्तम गाठींची निर्मिती आणि पानांवर कोणत्याही रोगाची किंवा किडीची लक्षणे नसलेली गर्द हिरवीगार पाने.",
                        "action": "संतुलित खत व्यवस्थापन (नत्र, स्फुरद, पालाश, गंधक), वेळेवर पाणी आणि नियमित शेताची पाहणी चालू ठेवावी."
                },
                "soybeanRust": {
                        "title": "सोयाबीन तांबेरा",
                        "desc": "फॅकोस्पोरा पॅचिरायझी बुरशीमुळे होणारा घातक रोग. पानांच्या मागच्या बाजूवर तांबूस-तपकिरी रंगाचे फोड येतात आणि पाने वेगाने गळतात.",
                        "action": "रोगाच्या सुरुवातीला प्रोपिकोनाझोल किंवा टेब्युकोनाझोल फवारावे; तांबेरा सहनशील वाणांची लागवड करावी."
                },
                "soybeanMosaic": {
                        "title": "मोझॅक विषाणू रोग",
                        "desc": "बियाणे व मावा किडीद्वारे पसरणारा विषाणू. पाने आकसतात, सुरकुततात आणि त्यावर फिकट-गडद हिरव्या रंगाचे चट्टे दिसतात.",
                        "action": "प्रमाणित निरोगी बियाणे वापरा, पिवळे चिकट सापळे लावा आणि इमिडाक्लोप्रिडने मावा किडींचे नियंत्रण करा."
                },
                "soybeanSeptoria": {
                        "title": "सेप्टोरिया करपा",
                        "desc": "उष्ण व दमट वातावरणात पसरणारा बुरशीजन्य रोग. खालच्या पानांवर कोनीय तपकिरी डाग पडून पाने पिवळी पडतात.",
                        "action": "मँकोझेब किंवा पायरॅक्लोस्ट्रोबिनची फवारणी करा; ज्वारी किंवा मका पिकासोबत २ वर्षांची फेरपालट करा."
                },
                "soybeanFrogeye": {
                        "title": "फ्रॉग आय ठिपके",
                        "desc": "सार्कोस्पोरा बुरशीमुळे होणारा रोग. पानांवर पांढरा मध्यभाग आणि जांभळी कडा असलेले विशिष्ट डोळ्यासारखे डाग पडतात.",
                        "action": "शेंगा भरण्याच्या वेळी स्ट्रोबिल्युरिन किंवा ट्रायझोल बुरशीनाशके फवारावीत; पेरणीपूर्वी बीजप्रक्रिया करावी."
                },
                "soybeanPest": {
                        "title": "उंट अळी व लष्करी अळी",
                        "desc": "पाने आणि शेंगा कुरतडणाऱ्या अळ्यांचा प्रादुर्भाव. पाने जाळीदार होतात आणि उत्पादनाचे मोठे नुकसान होते.",
                        "action": "क्लोरँट्रानिलीप्रोल किंवा इमामेक्टिन बेन्झोएट फवारावे; शेतात कामगंध सापळे आणि पक्षी थांबे उभारावेत."
                }
        },
        "rejection": {
                "badge": "तपासणी फिल्टर: ऊस नसलेला फोटो",
                "badgeSugarcane": "तपासणी फिल्टर: ऊस नसलेला फोटो",
                "badgeCotton": "तपासणी फिल्टर: कापूस नसलेला फोटो",
                "badgeSoybean": "तपासणी फिल्टर: सोयाबीन नसलेला फोटो",
                "title": "तपासणी टप्प्यात फोटो नाकारला गेला",
                "notSugarcane": "अपलोड केलेला फोटो उसाच्या पानाचा असल्याचे ओळखता आले नाही. कृपया उसाच्या पानाचा स्पष्ट फोटो अपलोड करा.",
                "notCotton": "अपलोड केलेला फोटो कापसाच्या पानाचा असल्याचे ओळखता आले नाही. कृपया कापसाच्या पानाचा स्पष्ट फोटो अपलोड करा.",
                "notSoybean": "अपलोड केलेला फोटो सोयाबीनच्या पानाचा असल्याचे ओळखता आले नाही. कृपया सोयाबीनच्या पानाचा स्पष्ट फोटो अपलोड करा.",
                "poorQuality": "अपलोड केलेला फोटो अस्पष्ट (ब्लर) किंवा कमी दर्जाचा आहे. कृपया उसाच्या पानाचा स्वच्छ व स्पष्ट फोटो अपलोड करा.",
                "lowResolution": "फोटोचा रिझोल्यूशन खूप कमी आहे. कृपया अधिक स्पष्ट फोटो अपलोड करा.",
                "underexposed": "फोटोमध्ये खूप अंधार आहे. कृपया पुरेशा प्रकाशात काढलेला फोटो अपलोड करा.",
                "overexposed": "फोटो खूप पांढरा / अतिप्रकाशीत झाला आहे. कृपया योग्य प्रकाशात फोटो काढा.",
                "action": "कृपया उसाच्या पानाचा खरा फोटो निवडा किंवा खालील नमुना फोटोंचा वापर करा.",
                "actionSugarcane": "कृपया उसाच्या पानाचा खरा फोटो निवडा किंवा खालील नमुना फोटोंचा वापर करा.",
                "actionCotton": "कृपया कापसाच्या पानाचा खरा फोटो निवडा किंवा खालील नमुना फोटोंचा वापर करा.",
                "actionSoybean": "कृपया सोयाबीनच्या पानाचा खरा फोटो निवडा किंवा खालील नमुना फोटोंचा वापर करा."
        },
        "errors": {
                "generic": "निदानादरम्यान त्रुटी आली.",
                "invalidFileType": "अवैध फाईल प्रकार. कृपया योग्य पानाचा फोटो (JPG, PNG, WebP) अपलोड करा.",
                "sampleLoadFailed": "नमुना फोटो लोड करण्यात अयशस्वी: ",
                "diagnosisFailed": "रोग निदान अयशस्वी: ",
                "emptyFile": "अपलोड केलेली फाईल रिकामी आहे (० बाइट्स)."
        },
        "footer": {
                "tagline": "कृत्रिम बुद्धिमत्ता (AI) आधारित अचूक कृषी रोगनिदान प्रणाली",
                "model": "मॉडेल: ऑप्शन A हायब्रिड (DenseNet121 + 2-Token Transformer)",
                "backend": "बॅकएंड: FastAPI / PyTorch CPU इंजिन"
        }
}
    };

    function t(path, lang) {
        const targetLang = lang || currentLang;
        const dict = TRANSLATIONS[targetLang] || TRANSLATIONS['en'];
        const keys = path.split('.');
        let val = dict;

        for (const k of keys) {
            if (val && typeof val === 'object' && k in val) {
                val = val[k];
            } else {
                let fallbackVal = TRANSLATIONS['en'];
                for (const fk of keys) {
                    if (fallbackVal && typeof fallbackVal === 'object' && fk in fallbackVal) {
                        fallbackVal = fallbackVal[fk];
                    } else {
                        return path;
                    }
                }
                return fallbackVal;
            }
        }
        return val;
    }

    function getAdvisory(diseaseClass, lang, crop) {
        const targetLang = lang || currentLang;
        const dict = TRANSLATIONS[targetLang] || TRANSLATIONS['en'];
        const cropLower = (crop || '').toLowerCase();

        if (cropLower === 'soybean') {
            if (diseaseClass === 'Healthy' && dict.advisory && dict.advisory['Soybean_Healthy']) return dict.advisory['Soybean_Healthy'];
            if (diseaseClass === 'Rust' && dict.advisory && dict.advisory['Soybean_Rust']) return dict.advisory['Soybean_Rust'];
        }
        if (cropLower === 'cotton') {
            if (diseaseClass === 'Healthy' && dict.advisory && (dict.advisory['Healthy Cotton'] || dict.advisory['Cotton_Healthy'])) {
                return dict.advisory['Healthy Cotton'] || dict.advisory['Cotton_Healthy'];
            }
        }

        return (dict.advisory && dict.advisory[diseaseClass]) ||
               (dict.advisory && dict.advisory['Soybean_' + diseaseClass]) ||
               (dict.advisory && dict.advisory['Cotton_' + diseaseClass]) ||
               (TRANSLATIONS['en'].advisory && TRANSLATIONS['en'].advisory[diseaseClass]);
    }

    function getDiseaseDisplayName(diseaseClass, lang, crop) {
        const targetLang = lang || currentLang;
        const dict = TRANSLATIONS[targetLang] || TRANSLATIONS['en'];
        const cropLower = (crop || '').toLowerCase();

        if (cropLower === 'soybean') {
            if (diseaseClass === 'Healthy' && dict.diseaseNames && dict.diseaseNames['Soybean_Healthy']) return dict.diseaseNames['Soybean_Healthy'];
            if (diseaseClass === 'Rust' && dict.diseaseNames && dict.diseaseNames['Soybean_Rust']) return dict.diseaseNames['Soybean_Rust'];
        }
        if (cropLower === 'cotton') {
            if (diseaseClass === 'Healthy') {
                if (dict.diseaseNames && (dict.diseaseNames['Cotton_Healthy'] || dict.diseaseNames['Healthy Cotton'])) {
                    return dict.diseaseNames['Cotton_Healthy'] || dict.diseaseNames['Healthy Cotton'];
                }
                return targetLang === 'mr' ? 'निरोगी कापूस' : 'Healthy Cotton';
            }
        }

        return (dict.diseaseNames && dict.diseaseNames[diseaseClass]) ||
               (dict.diseaseNames && dict.diseaseNames['Soybean_' + diseaseClass]) ||
               (dict.diseaseNames && dict.diseaseNames['Cotton_' + diseaseClass]) ||
               diseaseClass;
    }

    function updateDOM() {
        document.documentElement.lang = currentLang;

        document.querySelectorAll('[data-i18n]').forEach((el) => {
            const key = el.getAttribute('data-i18n');
            const val = t(key);
            if (val !== undefined && typeof val === 'string') {
                el.textContent = val;
            }
        });

        document.querySelectorAll('[data-i18n-html]').forEach((el) => {
            const key = el.getAttribute('data-i18n-html');
            const val = t(key);
            if (val !== undefined && typeof val === 'string') {
                el.innerHTML = val;
            }
        });

        document.querySelectorAll('[data-i18n-title]').forEach((el) => {
            const key = el.getAttribute('data-i18n-title');
            const val = t(key);
            if (val !== undefined && typeof val === 'string') {
                el.setAttribute('title', val);
            }
        });

        document.querySelectorAll('.lang-btn').forEach((btn) => {
            const btnLang = btn.getAttribute('data-lang');
            if (btnLang === currentLang) {
                btn.classList.add('active');
                btn.setAttribute('aria-pressed', 'true');
            } else {
                btn.classList.remove('active');
                btn.setAttribute('aria-pressed', 'false');
            }
        });

        if (window.lucide && typeof window.lucide.createIcons === 'function') {
            window.lucide.createIcons();
        }
    }

    function setLanguage(lang) {
        if (lang !== 'en' && lang !== 'mr') return;
        currentLang = lang;
        try {
            localStorage.setItem(STORAGE_KEY, lang);
        } catch (e) {
            console.warn('localStorage is not accessible:', e);
        }

        updateDOM();
        window.dispatchEvent(new CustomEvent('languageChanged', { detail: { lang: currentLang } }));
    }

    function initLanguage() {
        let saved = 'en';
        try {
            saved = localStorage.getItem(STORAGE_KEY) || 'en';
        } catch (e) {
            saved = 'en';
        }
        if (saved !== 'en' && saved !== 'mr') saved = 'en';
        setLanguage(saved);
    }

    window.i18n = {
        t,
        getAdvisory,
        getDiseaseDisplayName,
        setLanguage,
        getLanguage: () => currentLang,
        updateDOM,
        initLanguage,
        TRANSLATIONS
    };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initLanguage);
    } else {
        initLanguage();
    }

})(window);
