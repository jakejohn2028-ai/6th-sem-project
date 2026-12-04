
let shapChart = null;
let reachChart = null;
let latestPredictionId = null;
let latestShapInsights = [];
let performanceRecords = [];

const $ = (id) => document.getElementById(id);


// API REQUEST

async function apiRequest(url, data, method = "POST") {
    const response = await fetch(url, {
        method,
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify(data)
    });

    const result = await response.json();

    if (!response.ok) {
        throw new Error(result.error || "Something went wrong.");
    }

    return result;
}


// BUTTON LOADING

function setButtonLoading(button, loading, originalText) {
    button.disabled = loading;
    button.textContent = loading ? "Please wait..." : originalText;
}


// FEATURE NAME FORMATTING

function cleanFeatureName(name) {
    return name
        .replace("numeric__", "")
        .replace("categorical__", "")
        .replaceAll("_", " ");
}


// REACH PREDICTION

$("predictionForm").addEventListener("submit", async (event) => {
    event.preventDefault();

    const button = event.submitter;
    const originalText = button.textContent;

    const resultPanel = $("predictionResult");

    const data = {
        post_name: $("postName").value.trim(),
        follower_count: Number($("followers").value),
        media_type: $("mediaType").value,
        content_category: $("contentCategory").value,
        post_hour: Number($("postHour").value),
        caption_length: Number($("captionLength").value),
        hashtags_count: Number($("hashtagsCount").value),
        has_call_to_action: $("cta").value === "yes",
        day_of_week: Number($("dayOfWeek").value)
    };

    setButtonLoading(button, true, originalText);

    try {
        const result = await apiRequest("/predict", data);

        latestPredictionId = result.prediction_id;
        latestShapInsights = result.shap_values || [];

        resultPanel.hidden = false;

        $("predictedReach").textContent =
            "Estimated reach: " +
            Number(result.predicted_reach).toLocaleString();

        $("performanceBucket").textContent =
            "Performance category: " + result.performance_bucket;

        renderShapChart(latestShapInsights);

        renderShapExplanation(latestShapInsights);

        await loadPerformanceHistory();

    } catch (error) {
        resultPanel.hidden = false;

        $("predictedReach").textContent =
            "Prediction failed: " + error.message;

    } finally {
        setButtonLoading(button, false, originalText);
    }
});


// SHAP CHART

function renderShapChart(shapValues) {
    const canvas = $("shapChart");
    const emptyState = $("shapEmptyState");

    if (!shapValues || shapValues.length === 0) {
        canvas.hidden = true;
        emptyState.hidden = false;
        return;
    }

    emptyState.hidden = true;
    canvas.hidden = false;

    const values = [...shapValues].sort(
        (a, b) => Math.abs(Number(b.impact)) - Math.abs(Number(a.impact))
    );

    const labels = values.map(item =>
        cleanFeatureName(item.feature)
    );

    const impacts = values.map(item =>
        Number(item.impact)
    );

    if (shapChart) {
        shapChart.destroy();
    }

    shapChart = new Chart(canvas, {
        type: "bar",

        data: {
            labels: labels,

            datasets: [{
                label: "SHAP contribution",
                data: impacts,

                backgroundColor: impacts.map(value =>
                    value >= 0 ? "#63d9a5" : "#ef83c8"
                ),

                borderRadius: 5,
                barThickness: 18
            }]
        },

        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    labels: {
                        color: "#d8d4e5"
                    }
                },

                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const value = context.raw;

                            return (value >= 0
                                ? "Positive contribution: "
                                : "Negative contribution: ") +
                                Math.abs(value).toLocaleString(undefined, {
                                    maximumFractionDigits: 2
                                });
                        }
                    }
                }
            },

            scales: {
                x: {
                    title: {
                        display: true,
                        text: "SHAP contribution (reach)",
                        color: "#d8d4e5"
                    },

                    ticks: {
                        color: "#a09db5"
                    },

                    grid: {
                        color: "rgba(255,255,255,0.07)"
                    }
                },

                y: {
                    ticks: {
                        color: "#d8d4e5"
                    },

                    grid: {
                        display: false
                    }
                }
            }
        }
    });
}


// SHAP EXPLANATION

function renderShapExplanation(shapValues) {
    const container = $("shapExplanation");

    container.replaceChildren();

    if (!shapValues || shapValues.length === 0) {
        container.textContent =
            "Generate a prediction to see which factors influenced the result.";
        return;
    }

    const heading = document.createElement("p");

    heading.textContent =
        "Main factors influencing this prediction:";

    container.appendChild(heading);

    const list = document.createElement("ul");

    const sortedValues = [...shapValues].sort(
        (a, b) => Math.abs(Number(b.impact)) - Math.abs(Number(a.impact))
    );

    sortedValues.slice(0, 5).forEach(item => {
        const row = document.createElement("li");

        const impact = Number(item.impact);

        const direction = impact >= 0
            ? "increased"
            : "decreased";

        row.textContent =
            `${cleanFeatureName(item.feature)} ${direction} the prediction by approximately ${Math.abs(impact).toLocaleString(undefined, {
                maximumFractionDigits: 2
            })} reach.`;

        list.appendChild(row);
    });

    container.appendChild(list);

    const note = document.createElement("p");

    note.textContent =
        "These values represent the model's feature contributions, not proof of cause and effect.";

    container.appendChild(note);
}


// CAPTION OPTIMIZATION

$("captionForm").addEventListener("submit", async (event) => {
    event.preventDefault();

    const button = event.submitter;
    const originalText = button.textContent;

    const resultPanel = $("captionResult");

    const data = {
        caption: $("originalCaption").value.trim(),
        style: $("captionStyle").value,
        language: $("captionLanguage").value,
        shap_insights: latestShapInsights
    };

    if (!data.caption) {
        alert("Please enter an original caption.");
        return;
    }

    setButtonLoading(button, true, originalText);

    try {
        const result = await apiRequest("/optimize-caption", data);

        resultPanel.hidden = false;

        $("optimizedCaption").textContent =
            result.optimized_caption || "No optimized caption returned.";

        $("compareOriginal").textContent =
            result.original_caption || data.caption;

        $("compareStandard").textContent =
            result.standard_caption || "Not generated.";

        $("compareShap").textContent =
            result.shap_guided_caption ||
            result.optimized_caption ||
            "Not generated.";

    } catch (error) {
        resultPanel.hidden = false;

        $("optimizedCaption").textContent =
            "Caption optimization failed: " + error.message;

    } finally {
        setButtonLoading(button, false, originalText);
    }
});


// CAPTION QUALITY ANALYSIS

$("analyzeCaptionBtn").addEventListener("click", async () => {
    const button = $("analyzeCaptionBtn");
    const originalText = button.textContent;

    const resultPanel = $("qualityResult");

    const caption = $("originalCaption").value.trim();

    if (!caption) {
        alert("Please enter an original caption first.");
        return;
    }

    setButtonLoading(button, true, originalText);

    try {
        const result = await apiRequest("/analyze-caption", {
            caption
        });

        resultPanel.hidden = false;

        $("readabilityScore").textContent =
            result.readability ?? "Unavailable";

        $("sentimentScore").textContent =
            result.sentiment ?? "Unavailable";

        const structure = result.structure || {};

        $("structureScore").textContent =
            `Words: ${structure.word_count ?? "—"} | Sentences: ${structure.sentence_count ?? "—"} | Hashtags: ${structure.hashtag_count ?? "—"} | CTA: ${structure.has_call_to_action ? "Yes" : "No"}`;

    } catch (error) {
        resultPanel.hidden = false;

        $("readabilityScore").textContent =
            "Analysis failed: " + error.message;

    } finally {
        setButtonLoading(button, false, originalText);
    }
});


// NORMALIZE DATABASE RECORDS

function normalizeRecord(record) {
    if (Array.isArray(record)) {
        return {
            id: record[0],
            post_name: record[1],
            predicted_reach: record[2],
            actual_reach: record[3],
            prediction_date: record[4],
            actual_reach_date: record[5],
            difference: record[6]
        };
    }

    return record;
}


// LOAD PERFORMANCE HISTORY

async function loadPerformanceHistory() {
    const response = await fetch("/performance");

    if (!response.ok) {
        throw new Error("Could not load performance history.");
    }

    const result = await response.json();

    performanceRecords = (result.history || []).map(normalizeRecord);

    renderPerformanceHistory();
    renderPerformanceDropdown();
    renderReachComparisonChart();
}


// PERFORMANCE HISTORY TABLE

function renderPerformanceHistory() {
    const table = $("performanceHistory");

    table.replaceChildren();

    if (performanceRecords.length === 0) {
        const row = table.insertRow();
        const cell = row.insertCell();

        cell.colSpan = 4;
        cell.className = "text-center";
        cell.textContent = "No performance records yet.";

        return;
    }

    performanceRecords.forEach(record => {
        const row = table.insertRow();

        const actual = record.actual_reach === null ||
                       record.actual_reach === undefined
            ? "Not entered"
            : Number(record.actual_reach).toLocaleString();

        const difference = record.difference === null ||
                           record.difference === undefined
            ? "Pending"
            : Number(record.difference).toLocaleString();

        const values = [
            record.post_name,
            Number(record.predicted_reach).toLocaleString(),
            actual,
            difference
        ];

        values.forEach(value => {
            const cell = row.insertCell();
            cell.textContent = value;
        });
    });
}


// POST SELECTION DROPDOWN

function renderPerformanceDropdown() {
    const dropdown = $("performancePost");

    const previousSelection = dropdown.value;

    dropdown.replaceChildren();

    const defaultOption = document.createElement("option");
    defaultOption.value = "";
    defaultOption.textContent = "Select a post";

    dropdown.appendChild(defaultOption);

    const pendingRecords = performanceRecords.filter(record =>
        record.actual_reach === null ||
        record.actual_reach === undefined
    );

    if (pendingRecords.length === 0) {
        const option = document.createElement("option");
        option.value = "";
        option.textContent = "No posts awaiting actual reach";
        option.disabled = true;

        dropdown.appendChild(option);
        return;
    }

    pendingRecords.forEach(record => {
        const option = document.createElement("option");

        option.value = record.id;

        option.textContent =
            `${record.post_name} — Predicted: ${Number(record.predicted_reach).toLocaleString()}`;

        dropdown.appendChild(option);
    });

    if (pendingRecords.some(record =>
        String(record.id) === previousSelection
    )) {
        dropdown.value = previousSelection;
    }
}


// REACH COMPARISON LINE GRAPH

function renderReachComparisonChart() {
    const canvas = $("reachComparisonChart");
    const emptyState = $("reachChartEmptyState");

    const records = [...performanceRecords].reverse();

    if (records.length === 0) {
        canvas.hidden = true;
        emptyState.hidden = false;

        if (reachChart) {
            reachChart.destroy();
            reachChart = null;
        }

        return;
    }

    canvas.hidden = false;
    emptyState.hidden = true;

    const labels = records.map(record =>
        record.post_name
    );

    const predictedValues = records.map(record =>
        Number(record.predicted_reach)
    );

    const actualValues = records.map(record =>
        record.actual_reach === null ||
        record.actual_reach === undefined
            ? null
            : Number(record.actual_reach)
    );

    if (reachChart) {
        reachChart.destroy();
    }

    reachChart = new Chart(canvas, {
        type: "line",

        data: {
            labels: labels,

            datasets: [
                {
                    label: "Predicted Reach",
                    data: predictedValues,
                    borderColor: "#9b8afb",
                    backgroundColor: "rgba(155, 138, 251, 0.12)",
                    borderWidth: 3,
                    tension: 0.35,
                    fill: false,
                    pointRadius: 5,
                    pointHoverRadius: 7
                },

                {
                    label: "Actual Reach",
                    data: actualValues,
                    borderColor: "#63d9a5",
                    backgroundColor: "rgba(99, 217, 165, 0.12)",
                    borderWidth: 3,
                    tension: 0.35,
                    fill: false,
                    spanGaps: false,
                    pointRadius: 5,
                    pointHoverRadius: 7
                }
            ]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            interaction: {
                intersect: false,
                mode: "index"
            },

            plugins: {
                legend: {
                    position: "top",
                    labels: {
                        color: "#d8d4e5"
                    }
                },

                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const value = context.raw;

                            return `${context.dataset.label}: ${
                                value === null
                                    ? "Not entered"
                                    : Number(value).toLocaleString()
                            }`;
                        }
                    }
                }
            },

            scales: {
                x: {
                    title: {
                        display: true,
                        text: "Posts",
                        color: "#d8d4e5"
                    },

                    ticks: {
                        color: "#a09db5"
                    },

                    grid: {
                        display: false
                    }
                },

                y: {
                    beginAtZero: true,

                    title: {
                        display: true,
                        text: "Reach",
                        color: "#d8d4e5"
                    },

                    ticks: {
                        color: "#a09db5"
                    },

                    grid: {
                        color: "rgba(255,255,255,0.07)"
                    }
                }
            }
        }
    });
}


// SAVE ACTUAL REACH

$("performanceForm").addEventListener("submit", async (event) => {
    event.preventDefault();

    const button = event.submitter;
    const originalText = button.textContent;

    const postId = $("performancePost").value;
    const actualReach = Number($("actualReach").value);

    if (!postId) {
        alert("Please select a post first.");
        return;
    }

    if (!Number.isFinite(actualReach) || actualReach < 0) {
        alert("Please enter a valid actual reach.");
        return;
    }

    setButtonLoading(button, true, originalText);

    try {
        await apiRequest(
            `/performance/${postId}`,
            {
                actual_reach: actualReach
            },
            "PUT"
        );

        $("actualReach").value = "";

        await loadPerformanceHistory();

        alert("Actual reach saved successfully!");

    } catch (error) {
        alert("Could not save actual reach: " + error.message);

    } finally {
        setButtonLoading(button, false, originalText);
    }
});


// INITIAL LOAD

loadPerformanceHistory().catch(error => {
    console.error("Performance history loading error:", error);

    $("performanceHistory").innerHTML =
        '<tr><td colspan="4" class="text-center">Could not load performance history.</td></tr>';

    $("performancePost").innerHTML =
        '<option value="">Could not load posts</option>';
});
