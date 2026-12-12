/**
 * PhytoMedic Sugarcane Disease Classification - Client Application
 * ================================================================
 * Handles interactive file drag-and-drop, sample loading, preview rendering,
 * real-time API communication with FastAPI backend, dynamic metric visualizations,
 * two-stage validation gating error interception, and seamless multi-language runtime switching.
 */

document.addEventListener("DOMContentLoaded", () => {
    // DOM Elements - Image Upload & Controls
    const dropZone = document.getElementById("drop-zone");
    const fileInput = document.getElementById("file-input");
    const browseBtn = document.getElementById("browse-btn");
    const dropZonePrompt = document.getElementById("drop-zone-prompt");
    const previewContainer = document.getElementById("preview-container");
    const previewImg = document.getElementById("preview-img");
    const metaFilename = document.getElementById("meta-filename");
    const metaFilesize = document.getElementById("meta-filesize");
    const removeBtn = document.getElementById("remove-btn");
    const detectBtn = document.getElementById("detect-btn");
    const resetBtn = document.getElementById("reset-btn");
    const scanningBar = document.getElementById("scanning-bar");

    // Status & Feedback Elements
    const serverStatus = document.getElementById("server-status");
    const errorBanner = document.getElementById("error-banner");
    const errorText = document.getElementById("error-text");
    const errorClose = document.getElementById("error-close");

    // Result State Elements
    const resultPlaceholder = document.getElementById("result-placeholder");
    const loadingContainer = document.getElementById("loading-container");
    const predictionCard = document.getElementById("prediction-card");
    const rejectionCard = document.getElementById("rejection-card");
    const rejectionBadge = document.getElementById("rejection-badge");
    const rejectionTitle = document.getElementById("rejection-title");
    const rejectionMsg = document.getElementById("rejection-msg");
    const rejectionAction = document.getElementById("rejection-action");

    const lowConfidenceBanner = document.getElementById("low-confidence-banner");
    const lowConfidenceMsg = document.getElementById("low-confidence-msg");
    const diseaseTitle = document.getElementById("disease-title");
    const diseaseBadge = document.getElementById("disease-badge");
    const confidenceVal = document.getElementById("confidence-val");

    // Dynamic Workspace & Header Elements
    const workspaceTitle = document.getElementById("workspace-title");
    const workspaceSubtitle = document.getElementById("workspace-subtitle");
    const placeholderDesc = document.getElementById("placeholder-desc");
    const placeholderSpec = document.getElementById("placeholder-spec");
    const cropIndicatorText = document.getElementById("crop-indicator-text");

    // Advisory Elements
    const advPathogen = document.getElementById("adv-pathogen");
    const advSymptoms = document.getElementById("adv-symptoms");
    const advRemedy = document.getElementById("adv-remedy");

    // Sample Chips
    const sampleChips = document.querySelectorAll(".sample-chip");

    // Language Switcher Buttons
    const langBtnEn = document.getElementById("lang-btn-en");
    const langBtnMr = document.getElementById("lang-btn-mr");

    // Listen / TTS Elements
    const listenBtn = document.getElementById("listen-btn");
    const listenBtnText = document.getElementById("listen-btn-text");
    const listenIcon = document.getElementById("listen-icon");

    // State Variables
    let currentSelectedFile = null;
    let currentPredictionResult = null; // Stores last API prediction payload for instant re-translation
    let isServerOnline = false;
    const CONFIDENCE_THRESHOLD = 0.70; // 70% threshold for low-confidence alert
    const API_BASE_URL = window.location.origin;

    // Audio / Speech State
    let currentAudio = null;
    let isAudioLoading = false;
    let isAudioPlaying = false;
    let audioAbortController = null;

    // =========================================================================
    // 1. Language Switcher Integration
    // =========================================================================
    if (langBtnEn) {
        langBtnEn.addEventListener("click", () => {
            if (window.i18n) window.i18n.setLanguage("en");
        });
    }

    if (langBtnMr) {
        langBtnMr.addEventListener("click", () => {
            if (window.i18n) window.i18n.setLanguage("mr");
        });
    }

    // Listen for language changes to update dynamic runtime components
    window.addEventListener("languageChanged", () => {
        // Stop any active speech upon language switch
        stopSpeech();

        // Update server status message
        updateServerStatusDisplay();

        // Update workspace crop title & subtitle dynamically
        updateWorkspaceCropDisplay();

        // If prediction results or rejection results are currently displayed, immediately re-render in new language
        if (currentPredictionResult) {
            displayDiagnosisResults(currentPredictionResult);
        }
    });

    // =========================================================================
    // 2. Health Check Routine
    // =========================================================================
    function updateServerStatusDisplay() {
        if (!serverStatus) return;
        const indicator = serverStatus.querySelector(".status-indicator");
        const statusText = serverStatus.querySelector(".status-text");

        if (isServerOnline) {
            indicator.className = "status-indicator online";
            statusText.textContent = window.i18n ? window.i18n.t("status.ready") : "API Ready (Option A Loaded)";
        } else {
            indicator.className = "status-indicator offline";
            statusText.textContent = window.i18n ? window.i18n.t("status.disconnected") : "API Disconnected";
        }
    }

    async function checkServerHealth() {
        try {
            const response = await fetch(`${API_BASE_URL}/health`);
            if (response.ok) {
                isServerOnline = true;
            } else {
                isServerOnline = false;
            }
        } catch (err) {
            isServerOnline = false;
        }
        updateServerStatusDisplay();
    }

    checkServerHealth();
    setInterval(checkServerHealth, 20000);

    // =========================================================================
    // Crop Selection State & Handlers
    // =========================================================================
    let selectedCrop = "sugarcane";
    const cropSugarcaneCard = document.getElementById("crop-sugarcane");
    const cropCottonCard = document.getElementById("crop-cotton");
    const cropSoybeanCard = document.getElementById("crop-soybean");
    const sugarcaneSampleChips = document.getElementById("sugarcane-sample-chips");
    const cottonSampleChips = document.getElementById("cotton-sample-chips");
    const soybeanSampleChips = document.getElementById("soybean-sample-chips");

    function updateWorkspaceCropDisplay() {
        if (!window.i18n) return;

        let titleKey = "workspace.titleSugarcane";
        let subtitleKey = "workspace.subtitleSugarcane";
        let placeholderDescKey = "placeholder.descSugarcane";
        let placeholderSpecKey = "placeholder.specSugarcane";
        let cropIndicatorKey = "result.cropIndicatorSugarcane";

        if (selectedCrop === "cotton") {
            titleKey = "workspace.titleCotton";
            subtitleKey = "workspace.subtitleCotton";
            placeholderDescKey = "placeholder.descCotton";
            placeholderSpecKey = "placeholder.specCotton";
            cropIndicatorKey = "result.cropIndicatorCotton";
        } else if (selectedCrop === "soybean") {
            titleKey = "workspace.titleSoybean";
            subtitleKey = "workspace.subtitleSoybean";
            placeholderDescKey = "placeholder.descSoybean";
            placeholderSpecKey = "placeholder.specSoybean";
            cropIndicatorKey = "result.cropIndicatorSoybean";
        }

        if (workspaceTitle) {
            workspaceTitle.textContent = window.i18n.t(titleKey);
        }
        if (workspaceSubtitle) {
            workspaceSubtitle.textContent = window.i18n.t(subtitleKey);
        }
        if (placeholderDesc) {
            placeholderDesc.innerHTML = window.i18n.t(placeholderDescKey);
        }
        if (placeholderSpec) {
            placeholderSpec.textContent = window.i18n.t(placeholderSpecKey);
        }
        if (cropIndicatorText) {
            cropIndicatorText.textContent = window.i18n.t(cropIndicatorKey);
        }
    }

    function selectCrop(cropName) {
        selectedCrop = cropName.toLowerCase();
        [cropSugarcaneCard, cropCottonCard, cropSoybeanCard].forEach(card => card && card.classList.remove("active"));
        [sugarcaneSampleChips, cottonSampleChips, soybeanSampleChips].forEach(chips => chips && chips.classList.add("hidden"));

        if (selectedCrop === "soybean") {
            if (cropSoybeanCard) cropSoybeanCard.classList.add("active");
            if (soybeanSampleChips) soybeanSampleChips.classList.remove("hidden");
        } else if (selectedCrop === "cotton") {
            if (cropCottonCard) cropCottonCard.classList.add("active");
            if (cottonSampleChips) cottonSampleChips.classList.remove("hidden");
        } else {
            selectedCrop = "sugarcane";
            if (cropSugarcaneCard) cropSugarcaneCard.classList.add("active");
            if (sugarcaneSampleChips) sugarcaneSampleChips.classList.remove("hidden");
        }
        updateWorkspaceCropDisplay();
        resetFileInput();
    }

    if (cropSugarcaneCard) {
        cropSugarcaneCard.addEventListener("click", () => selectCrop("sugarcane"));
    }
    if (cropCottonCard) {
        cropCottonCard.addEventListener("click", () => selectCrop("cotton"));
    }
    if (cropSoybeanCard) {
        cropSoybeanCard.addEventListener("click", () => selectCrop("soybean"));
    }

    // Initialize workspace title & subtitle according to default selected crop
    updateWorkspaceCropDisplay();

    // =========================================================================
    // 3. File Selection & Drag-and-Drop Handlers
    // =========================================================================
    browseBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    dropZone.addEventListener("click", () => {
        if (!currentSelectedFile) {
            fileInput.click();
        }
    });

    ["dragenter", "dragover"].forEach((eventName) => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.add("drag-over");
        });
    });

    ["dragleave", "drop"].forEach((eventName) => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.remove("drag-over");
        });
    });

    dropZone.addEventListener("drop", (e) => {
        const files = e.dataTransfer.files;
        if (files && files.length > 0) {
            handleFileSelection(files[0]);
        }
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files && e.target.files.length > 0) {
            handleFileSelection(e.target.files[0]);
        }
    });

    function formatFileSize(bytes) {
        if (bytes < 1024) return bytes + " B";
        else if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
        else return (bytes / 1048576).toFixed(2) + " MB";
    }

    function handleFileSelection(file) {
        hideError();

        // Validate MIME type & file extension
        const validTypes = ["image/jpeg", "image/png", "image/webp", "image/jpg", "image/bmp"];
        if (!validTypes.includes(file.type) && !file.name.match(/\.(jpg|jpeg|png|webp|bmp)$/i)) {
            const errorMsg = window.i18n ? window.i18n.t("errors.invalidFileType") : "Invalid file type. Please upload a standard leaf photo (JPG, PNG, WebP).";
            showError(errorMsg);
            return;
        }

        currentSelectedFile = file;

        // Populate Preview
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src = e.target.result;
            metaFilename.textContent = file.name;
            metaFilesize.textContent = formatFileSize(file.size);

            dropZonePrompt.classList.add("hidden");
            previewContainer.classList.remove("hidden");
            detectBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    removeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        resetFileInput();
    });

    function resetFileInput() {
        stopSpeech();
        currentSelectedFile = null;
        fileInput.value = "";
        previewImg.src = "";
        dropZonePrompt.classList.remove("hidden");
        previewContainer.classList.add("hidden");
        detectBtn.disabled = true;
    }

    // =========================================================================
    // 4. Quick Sample Image Loaders
    // =========================================================================
    document.querySelectorAll(".sample-chip").forEach((chip) => {
        chip.addEventListener("click", async (e) => {
            e.preventDefault();
            const samplePath = chip.getAttribute("data-path");
            const sampleName = chip.getAttribute("data-sample") + "_sample.jpeg";

            try {
                const res = await fetch(samplePath);
                if (!res.ok) throw new Error("Could not load sample image");
                const blob = await res.blob();
                const file = new File([blob], sampleName, { type: "image/jpeg" });
                handleFileSelection(file);
            } catch (err) {
                const prefix = window.i18n ? window.i18n.t("errors.sampleLoadFailed") : "Unable to load sample image: ";
                showError(prefix + err.message);
            }
        });
    });

    // =========================================================================
    // 5. Disease Detection & Gating Interception (API Communication)
    // =========================================================================
    detectBtn.addEventListener("click", async () => {
        if (!currentSelectedFile) return;

        hideError();
        setLoadingState(true);

        const formData = new FormData();
        formData.append("file", currentSelectedFile);
        formData.append("crop", selectedCrop);

        try {
            const response = await fetch(`${API_BASE_URL}/predict`, {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                const errData = await response.json().catch(() => ({}));
                throw new Error(errData.detail || `Server error: ${response.status}`);
            }

            const result = await response.json();
            displayDiagnosisResults(result);
        } catch (err) {
            console.error("Diagnosis error:", err);
            const prefix = window.i18n ? window.i18n.t("errors.diagnosisFailed") : "Diagnosis failed: ";
            showError(`${prefix}${err.message}`);
            setLoadingState(false);
        }
    });

    function setLoadingState(isLoading) {
        if (isLoading) {
            resultPlaceholder.classList.add("hidden");
            predictionCard.classList.add("hidden");
            if (rejectionCard) rejectionCard.classList.add("hidden");
            loadingContainer.classList.remove("hidden");
            scanningBar.classList.remove("hidden");
            detectBtn.disabled = true;

            // Progressive step highlights
            setTimeout(() => document.getElementById("step-2")?.classList.add("active"), 400);
            setTimeout(() => document.getElementById("step-3")?.classList.add("active"), 800);
        } else {
            loadingContainer.classList.add("hidden");
            scanningBar.classList.add("hidden");
            detectBtn.disabled = !currentSelectedFile;

            // Reset step classes
            document.getElementById("step-2")?.classList.remove("active");
            document.getElementById("step-3")?.classList.remove("active");
        }
    }

    function displayDiagnosisResults(data) {
        stopSpeech();
        setLoadingState(false);
        currentPredictionResult = data; // Persist for real-time language toggling

        // =====================================================================
        // =====================================================================
        // CASE A: Image Rejected by Validation Gate (Non-crop or Quality)
        // =====================================================================
        const isCropRejected = data.status === "rejected" || 
            (data.crop === "Sugarcane" && data.is_sugarcane === false) ||
            (data.crop === "Cotton" && data.is_cotton === false) ||
            (data.crop === "Soybean" && data.is_soybean === false);

        if (isCropRejected) {
            if (predictionCard) predictionCard.classList.add("hidden");
            if (rejectionCard) {
                rejectionCard.classList.remove("hidden");

                // Determine active crop context
                const cropContext = (data.crop || selectedCrop || "sugarcane").toLowerCase();

                let badgeKey = "rejection.badgeSugarcane";
                let actionKey = "rejection.actionSugarcane";
                let notCropKey = "rejection.notSugarcane";

                if (cropContext === "cotton") {
                    badgeKey = "rejection.badgeCotton";
                    actionKey = "rejection.actionCotton";
                    notCropKey = "rejection.notCotton";
                } else if (cropContext === "soybean") {
                    badgeKey = "rejection.badgeSoybean";
                    actionKey = "rejection.actionSoybean";
                    notCropKey = "rejection.notSoybean";
                }

                // Determine localized message based on rejection reason
                let localizedMsg = window.i18n ? window.i18n.t(notCropKey) : "The uploaded image was not recognized as a genuine leaf of this crop.";
                
                if (data.rejection_reason === "poor_quality_blur") {
                    localizedMsg = window.i18n ? window.i18n.t("rejection.poorQuality") : "The uploaded image is too blurry or low quality. Please capture a well-focused photo.";
                } else if (data.rejection_reason === "low_resolution") {
                    localizedMsg = window.i18n ? window.i18n.t("rejection.lowResolution") : "Image resolution is too low. Please upload a higher resolution photo.";
                } else if (data.rejection_reason === "underexposed") {
                    localizedMsg = window.i18n ? window.i18n.t("rejection.underexposed") : "Image is too dark / underexposed. Please capture a well-lit photo.";
                } else if (data.rejection_reason === "overexposed") {
                    localizedMsg = window.i18n ? window.i18n.t("rejection.overexposed") : "Image is washed out / overexposed. Please capture a balanced photo.";
                } else if (data.rejection_reason === "not_cotton") {
                    localizedMsg = window.i18n ? window.i18n.t("rejection.notCotton") : "The uploaded image was not recognized as a Cotton leaf. Please upload a clear photo of a Cotton leaf.";
                } else if (data.rejection_reason === "not_soybean") {
                    localizedMsg = window.i18n ? window.i18n.t("rejection.notSoybean") : "The uploaded image was not recognized as a Soybean leaf. Please upload a clear photo of a Soybean leaf.";
                } else if (data.rejection_reason === "not_sugarcane") {
                    localizedMsg = window.i18n ? window.i18n.t("rejection.notSugarcane") : "The uploaded image was not recognized as a Sugarcane leaf. Please upload a clear photo of a Sugarcane leaf.";
                }

                if (rejectionMsg) rejectionMsg.textContent = localizedMsg;
                if (rejectionBadge && window.i18n) rejectionBadge.textContent = window.i18n.t(badgeKey);
                if (rejectionTitle && window.i18n) rejectionTitle.textContent = window.i18n.t("rejection.title");
                if (rejectionAction && window.i18n) rejectionAction.textContent = window.i18n.t(actionKey);
            }

            if (window.lucide && typeof window.lucide.createIcons === "function") {
                window.lucide.createIcons();
            }
            return;
        }

        // =====================================================================
        // CASE B: Verified Leaf -> Render Disease Classification
        // =====================================================================
        if (rejectionCard) rejectionCard.classList.add("hidden");

        const predictedClass = data.disease;
        const confidence = data.confidence;
        const probs = data.class_probabilities || {};

        // Retrieve localized advisory from centralized i18n module with crop context
        const advisory = (window.i18n && window.i18n.getAdvisory(predictedClass, null, data.crop)) || {
            title: predictedClass,
            severity: "viral",
            badgeText: "Identified Pathogen",
            pathogen: "Specific pathogen data unavailable",
            symptoms: "Atypical lesion or discoloration on leaf surface.",
            remedy: "Isolate affected crops and consult a regional agronomist."
        };

        // 1. Primary Disease Title & Severity Badge
        diseaseTitle.textContent = advisory.title;
        diseaseBadge.textContent = advisory.badgeText;
        diseaseBadge.className = `disease-severity-badge ${advisory.severity}`;

        // 1b. Update Crop Indicator Badge
        if (cropIndicatorText && window.i18n) {
            const cropIndicatorKey = (data.crop === "Cotton") ? "result.cropIndicatorCotton" : ((data.crop === "Soybean") ? "result.cropIndicatorSoybean" : "result.cropIndicatorSugarcane");
            cropIndicatorText.textContent = window.i18n.t(cropIndicatorKey);
        }

        // 2. Numerical Confidence Display (exact percentage, unchanged across languages)
        confidenceVal.textContent = (confidence * 100).toFixed(1) + "%";

        // 3. Low-Confidence Alert Handling (< 70% threshold)
        if (confidence < CONFIDENCE_THRESHOLD) {
            if (lowConfidenceBanner) {
                lowConfidenceBanner.classList.remove("hidden");
                if (lowConfidenceMsg) {
                    lowConfidenceMsg.textContent = window.i18n
                        ? window.i18n.t("result.lowConfidenceWarning")
                        : "Prediction confidence is below optimal threshold. Please upload a clearer, well-lit image of the leaf for higher accuracy.";
                }
            }
        } else {
            if (lowConfidenceBanner) {
                lowConfidenceBanner.classList.add("hidden");
            }
        }

        // Helper function for semantic class colors across all supported crops
        function getProbClassColor(className, idx) {
            const lower = (className || "").toLowerCase();
            if (lower.includes("healthy")) return "green";
            if (lower.includes("bacterial") || lower.includes("redrot") || lower.includes("red rot")) return "red";
            if (lower.includes("mosaic")) return "amber";
            if (lower.includes("rust") || lower.includes("fusarium")) return "orange";
            if (lower.includes("yellow") || lower.includes("frogeye")) return "yellow";
            if (lower.includes("septoria")) return "red";
            if (lower.includes("curl")) return "purple";
            if (lower.includes("caterpillar") || lower.includes("pest") || lower.includes("semilooper")) return "purple";
            const fallbackPalette = ["green", "amber", "red", "orange", "yellow", "purple", "cyan"];
            return fallbackPalette[idx % fallbackPalette.length];
        }

        // 4. Class Probabilities Progress Bars & Localized Names
        const probListContainer = document.getElementById("prob-list");
        if (probListContainer && data.class_probabilities) {
            probListContainer.innerHTML = "";
            const classKeys = Object.keys(data.class_probabilities);
            classKeys.forEach((c, idx) => {
                const prob = data.class_probabilities[c] || 0.0;
                const pct = (prob * 100).toFixed(1);
                const colorClass = getProbClassColor(c, idx);
                const localizedName = (window.i18n && window.i18n.getDiseaseDisplayName(c, null, data.crop)) || c;
                const fillWidth = prob > 0 ? Math.max(parseFloat(pct), 1.2) : 0;

                const itemDiv = document.createElement("div");
                itemDiv.className = "prob-item";
                itemDiv.setAttribute("data-class", c);
                itemDiv.innerHTML = `
                    <div class="prob-meta">
                        <span class="prob-name"><span class="color-dot ${colorClass}"></span> <span class="class-label">${localizedName}</span></span>
                        <span class="prob-val">${pct}%</span>
                    </div>
                    <div class="progress-track">
                        <div class="progress-fill ${colorClass}" style="width: 0%"></div>
                    </div>
                `;
                probListContainer.appendChild(itemDiv);

                // Smoothly animate progress fill from 0% to target percentage
                requestAnimationFrame(() => {
                    const fillEl = itemDiv.querySelector(".progress-fill");
                    if (fillEl) {
                        fillEl.style.width = `${fillWidth}%`;
                    }
                });
            });
        }

        // 5. Agronomic Guidance Details
        advPathogen.textContent = advisory.pathogen;
        advSymptoms.textContent = advisory.symptoms;
        advRemedy.textContent = advisory.remedy;

        // 6. Reveal Prediction Card
        predictionCard.classList.remove("hidden");

        // Re-render Lucide icons dynamically added
        if (window.lucide && typeof window.lucide.createIcons === "function") {
            window.lucide.createIcons();
        }
    }

    // =========================================================================
    // 6. Reset & Error Handlers
    // =========================================================================
    resetBtn.addEventListener("click", () => {
        stopSpeech();
        resetFileInput();
        hideError();
        currentPredictionResult = null;
        if (rejectionCard) rejectionCard.classList.add("hidden");
        if (lowConfidenceBanner) lowConfidenceBanner.classList.add("hidden");
        predictionCard.classList.add("hidden");
        loadingContainer.classList.add("hidden");
        resultPlaceholder.classList.remove("hidden");
    });

    function showError(msg) {
        errorText.textContent = msg;
        errorBanner.classList.remove("hidden");
    }

    function hideError() {
        errorBanner.classList.add("hidden");
    }

    errorClose.addEventListener("click", hideError);

    // =========================================================================
    // 7. Text-to-Speech (TTS) Diagnosis Explanation Engine
    // =========================================================================
    function buildSpeechText(data, lang) {
        const predictedClass = data.disease;
        const advisory = (window.i18n && window.i18n.getAdvisory(predictedClass, lang, data.crop)) || {
            title: predictedClass,
            symptoms: "",
            remedy: "",
            pathogen: ""
        };

        const parts = [];

        if (lang === "mr") {
            // 1. Disease Name
            if (advisory.title) {
                parts.push(`रोगाचे नाव: ${advisory.title}।`);
            }
            // 2. Symptoms
            if (advisory.symptoms) {
                parts.push(`लक्षणे: ${advisory.symptoms}।`);
            }
            // 3. Diagnosis / Explanation
            let diag = `निदान: उपलब्ध छायाचित्र आणि लक्षणांच्या आधारे ${advisory.title} आढळला आहे।`;
            if (advisory.pathogen && !advisory.pathogen.includes("काही नाही")) {
                diag += ` रोगकारक: ${advisory.pathogen}।`;
            }
            parts.push(diag);
            // 4. Treatment / Cure
            if (advisory.remedy) {
                parts.push(`उपचार आणि उपाययोजना: ${advisory.remedy}।`);
            }
            // 5. Things to Avoid / Prevention (if available)
            if (advisory.prevention) {
                parts.push(`टाळावयाच्या गोष्टी: ${advisory.prevention}।`);
            }
        } else {
            // 1. Disease Name
            if (advisory.title) {
                parts.push(`Disease Name: ${advisory.title}.`);
            }
            // 2. Symptoms
            if (advisory.symptoms) {
                parts.push(`Symptoms: ${advisory.symptoms}.`);
            }
            // 3. Diagnosis / Explanation
            let diag = `Diagnosis: Based on leaf image analysis and symptoms, ${advisory.title} has been detected.`;
            if (advisory.pathogen && !advisory.pathogen.toLowerCase().includes("none")) {
                diag += ` Pathogen: ${advisory.pathogen}.`;
            }
            parts.push(diag);
            // 4. Treatment / Cure
            if (advisory.remedy) {
                parts.push(`Treatment and Recommended Action: ${advisory.remedy}.`);
            }
            // 5. Things to Avoid / Prevention (if available)
            if (advisory.prevention) {
                parts.push(`Things to Avoid: ${advisory.prevention}.`);
            }
        }

        return parts.join("\n\n");
    }

    function updateListenButtonUI(state) {
        if (!listenBtn) return;

        if (state === "speaking") {
            listenBtn.classList.remove("loading");
            listenBtn.classList.add("speaking");
            if (listenBtnText) {
                listenBtnText.textContent = window.i18n ? window.i18n.t("result.stopBtn") : "Stop";
            }
            listenBtn.setAttribute("title", window.i18n ? window.i18n.t("result.stopTitle") : "Stop audio playback");
            if (listenIcon) {
                listenIcon.setAttribute("data-lucide", "square");
            }
        } else if (state === "loading") {
            listenBtn.classList.remove("speaking");
            listenBtn.classList.add("loading");
            if (listenBtnText) {
                listenBtnText.textContent = window.i18n ? window.i18n.t("result.speakingBtn") : "Loading...";
            }
            listenBtn.setAttribute("title", window.i18n ? window.i18n.t("result.speakingBtn") : "Generating audio...");
            if (listenIcon) {
                listenIcon.setAttribute("data-lucide", "loader-2");
            }
        } else {
            listenBtn.classList.remove("speaking", "loading");
            if (listenBtnText) {
                listenBtnText.textContent = window.i18n ? window.i18n.t("result.listenBtn") : "Listen";
            }
            listenBtn.setAttribute("title", window.i18n ? window.i18n.t("result.listenTitle") : "Listen to diagnosis explanation");
            if (listenIcon) {
                listenIcon.setAttribute("data-lucide", "volume-2");
            }
        }

        if (window.lucide && typeof window.lucide.createIcons === "function") {
            window.lucide.createIcons();
        }
    }

    function stopSpeech() {
        if (audioAbortController) {
            audioAbortController.abort();
            audioAbortController = null;
        }
        if (currentAudio) {
            try {
                currentAudio.pause();
                currentAudio.currentTime = 0;
            } catch (e) {
                console.warn("Error stopping audio:", e);
            }
            currentAudio = null;
        }
        if ("speechSynthesis" in window) {
            try {
                window.speechSynthesis.cancel();
            } catch (e) {}
        }
        isAudioLoading = false;
        isAudioPlaying = false;
        updateListenButtonUI("idle");
    }

    async function speakDiagnosis() {
        // If currently loading or playing, clicking acts as Stop
        if (isAudioLoading || isAudioPlaying) {
            stopSpeech();
            return;
        }

        if (!currentPredictionResult || currentPredictionResult.status === "rejected") {
            return;
        }

        hideError();
        const lang = window.i18n ? window.i18n.getLanguage() : "en";
        const speechText = buildSpeechText(currentPredictionResult, lang);

        if (!speechText.trim()) {
            return;
        }

        isAudioLoading = true;
        updateListenButtonUI("loading");

        audioAbortController = new AbortController();

        try {
            const response = await fetch(`${API_BASE_URL}/tts`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    text: speechText,
                    lang: lang
                }),
                signal: audioAbortController.signal
            });

            if (!response.ok) {
                const errData = await response.json().catch(() => ({}));
                throw new Error(errData.detail || `Server returned error ${response.status}`);
            }

            const audioBlob = await response.blob();
            const audioUrl = URL.createObjectURL(audioBlob);
            const audio = new Audio(audioUrl);
            currentAudio = audio;

            audio.onplay = () => {
                isAudioLoading = false;
                isAudioPlaying = true;
                updateListenButtonUI("speaking");
            };

            audio.onended = () => {
                URL.revokeObjectURL(audioUrl);
                currentAudio = null;
                isAudioPlaying = false;
                isAudioLoading = false;
                updateListenButtonUI("idle");
            };

            audio.onerror = (e) => {
                console.error("HTML5 Audio playback error:", e);
                URL.revokeObjectURL(audioUrl);
                currentAudio = null;
                isAudioPlaying = false;
                isAudioLoading = false;
                updateListenButtonUI("idle");
                showError("Audio playback failed.");
            };

            await audio.play();
        } catch (err) {
            if (err.name === "AbortError") {
                console.log("Audio request aborted by user.");
            } else {
                console.error("TTS fetch or playback error:", err);
                showError(err.message || "Failed to generate speech audio.");
            }
            stopSpeech();
        }
    }

    if (listenBtn) {
        listenBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            speakDiagnosis();
        });
    }
});
