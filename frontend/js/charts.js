let mainChartInstance = null;
let attentionChartInstance = null;
let lossChartInstance = null;
let histLabelCount = 0;  // tracks how many labels belong to historical data

// Initialize Main Historical Chart
function renderMainChart(dates, prices) {
    const ctx = document.getElementById('mainChart').getContext('2d');
    
    if (mainChartInstance) {
        mainChartInstance.destroy();
    }

    mainChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: dates,
            datasets: [{
                label: 'Close Price',
                data: prices,
                borderColor: '#3b82f6',
                backgroundColor: 'rgba(59, 130, 246, 0.1)',
                borderWidth: 2,
                pointRadius: 0,
                pointHoverRadius: 4,
                fill: true,
                tension: 0.1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: {
                intersect: false,
                mode: 'index',
            },
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    backgroundColor: '#ffffff',
                    titleColor: '#1e293b',
                    bodyColor: '#64748b',
                    borderColor: '#e2e8f0',
                    borderWidth: 1,
                    padding: 10,
                    displayColors: false,
                    filter: (item) => {
                        // Hide CI band rows from tooltip
                        const label = item.dataset.label || '';
                        return !label.includes('CI');
                    },
                    callbacks: {
                        label: function(context) {
                            let label = context.dataset.label || '';
                            if (label === 'Forecast') label = 'Forecast';
                            else label = 'Close';
                            if (context.parsed.y !== null) {
                                label += ': ' + new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(context.parsed.y);
                            }
                            return label;
                        }
                    }
                },
                zoom: {
                    zoom: {
                        wheel: { enabled: true },
                        pinch: { enabled: true },
                        mode: 'x'
                    },
                    pan: {
                        enabled: true,
                        mode: 'x'
                    }
                }
            },
            scales: {
                x: {
                    grid: {
                        display: false,
                        drawBorder: false
                    },
                    ticks: {
                        color: '#64748b',
                        maxTicksLimit: 8
                    }
                },
                y: {
                    grid: {
                        color: '#e2e8f0',
                        drawBorder: false
                    },
                    ticks: {
                        color: '#64748b',
                        callback: function(value, index, values) {
                            return '$' + value;
                        }
                    }
                }
            }
        }
    });

    // Snapshot historical label count for clean forecast resets
    histLabelCount = dates.length;
}

// Multi-day forecast overlay with 95% CI shaded band
// isBullish → green (#10b981) when price rises, red (#ef4444) when it falls
function addForecastToChart(forecast, isBullish = true) {
    if (!mainChartInstance) return;

    // ── Resolve colors from direction ──────────────────────────────────
    const lineColor  = isBullish ? '#10b981' : '#ef4444';
    const fillColor  = isBullish
        ? 'rgba(16, 185, 129, 0.13)'
        : 'rgba(239, 68, 68, 0.13)';
    const glowColor  = isBullish
        ? 'rgba(16, 185, 129, 0.35)'
        : 'rgba(239, 68, 68, 0.35)';

    const hist    = mainChartInstance.data;

    // Reset labels & main dataset back to historical-only
    hist.labels.length              = histLabelCount;
    hist.datasets[0].data.length    = histLabelCount;

    const histLen   = histLabelCount;
    const lastClose = hist.datasets[0].data[histLen - 1];

    // Bridge arrays: null for every historical point except the last
    // (which connects the history line to the forecast line seamlessly)
    const bridgePad = [...Array(histLen - 1).fill(null), lastClose];
    const midArr    = [...bridgePad];
    const upperArr  = [...bridgePad];
    const lowerArr  = [...bridgePad];

    forecast.forEach(pt => {
        hist.labels.push(pt.date);
        midArr.push(pt.predicted);
        upperArr.push(pt.upper);
        lowerArr.push(pt.lower);
    });

    // Remove any existing forecast datasets
    hist.datasets.splice(1);

    // ── Dataset 1: upper CI boundary (invisible, fills to lower) ───────
    hist.datasets.push({
        label:           'Upper 95% CI',
        data:            upperArr,
        borderColor:     'transparent',
        backgroundColor: fillColor,
        borderWidth:     0,
        pointRadius:     0,
        fill:            '+1',      // fills DOWN to the lower CI dataset
        tension:         0.45,
        order:           3,
    });

    // ── Dataset 2: lower CI boundary (invisible, paired with upper) ─────
    hist.datasets.push({
        label:           'Lower 95% CI',
        data:            lowerArr,
        borderColor:     'transparent',
        backgroundColor: fillColor,
        borderWidth:     0,
        pointRadius:     0,
        fill:            false,
        tension:         0.45,
        order:           4,
    });

    // ── Dataset 3: forecast midline (dashed, colored by direction) ──────
    hist.datasets.push({
        label:                'Forecast',
        data:                 midArr,
        borderColor:          lineColor,
        backgroundColor:      'transparent',
        borderWidth:          2.5,
        borderDash:           [7, 4],
        // Larger glowing dot only at the final predicted point
        pointRadius:          (ctx) => ctx.dataIndex === midArr.length - 1 ? 6 : 0,
        pointHoverRadius:     (ctx) => ctx.dataIndex === midArr.length - 1 ? 8 : 3,
        pointBackgroundColor: lineColor,
        pointBorderColor:     '#ffffff',
        pointBorderWidth:     2,
        fill:                 false,
        tension:              0.45,
        order:                2,
    });

    mainChartInstance.update();
}



function renderAttentionChart(weights) {
    const ctx = document.getElementById('attentionChart').getContext('2d');
    if (attentionChartInstance) {
        attentionChartInstance.destroy();
    }
    
    const labels = Array.from({length: weights.length}, (_, i) => `T-${weights.length - i}`);
    
    attentionChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Attention Weight',
                data: weights,
                backgroundColor: 'rgba(59, 130, 246, 0.8)',
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    grid: { display: false }
                },
                y: {
                    grid: { color: '#e2e8f0' }
                }
            }
        }
    });
}

// Training + Validation Loss Curves Chart
// Accepts: epochs[], trainLoss[], valLoss[]   (val replaces the old LSTM dummy line)
function renderLossChart(epochs, trainLoss, valLoss) {
    const ctx = document.getElementById('lossChart').getContext('2d');

    if (lossChartInstance) {
        lossChartInstance.destroy();
    }

    lossChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: epochs,
            datasets: [
                {
                    label: 'Train Loss',
                    data: trainLoss,
                    borderColor: '#3b82f6',
                    backgroundColor: 'rgba(59, 130, 246, 0.08)',
                    borderWidth: 2.5,
                    pointRadius: 0,
                    pointHoverRadius: 5,
                    pointHoverBackgroundColor: '#3b82f6',
                    fill: true,
                    tension: 0.4
                },
                {
                    label: 'Val Loss',
                    data: valLoss,
                    borderColor: '#f59e0b',
                    backgroundColor: 'rgba(245, 158, 11, 0.08)',
                    borderWidth: 2.5,
                    borderDash: [5, 3],
                    pointRadius: 0,
                    pointHoverRadius: 5,
                    pointHoverBackgroundColor: '#f59e0b',
                    fill: true,
                    tension: 0.4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { intersect: false, mode: 'index' },
            plugins: {
                legend: {
                    display: true,
                    position: 'top',
                    labels: {
                        color: '#64748b',
                        usePointStyle: true,
                        pointStyle: 'circle',
                        padding: 20,
                        font: { size: 13, family: 'Inter' }
                    }
                },
                tooltip: {
                    backgroundColor: '#1e293b',
                    titleColor: '#f1f5f9',
                    bodyColor: '#94a3b8',
                    borderColor: '#334155',
                    borderWidth: 1,
                    padding: 12,
                    callbacks: {
                        title: (items) => `Epoch ${items[0].label}`,
                        label: (ctx) => ` ${ctx.dataset.label}: ${ctx.parsed.y.toFixed(5)}`
                    }
                }
            },
            scales: {
                x: {
                    title: { display: true, text: 'Epoch', color: '#64748b', font: { size: 12 } },
                    grid: { display: false, drawBorder: false },
                    ticks: { color: '#64748b', maxTicksLimit: 10 }
                },
                y: {
                    title: { display: true, text: 'Loss (MSE)', color: '#64748b', font: { size: 12 } },
                    grid: { color: 'rgba(226,232,240,0.5)', drawBorder: false },
                    ticks: { color: '#64748b', callback: (v) => v.toFixed(4) }
                }
            }
        }
    });
}

// ── Actual vs Predicted backtest chart ───────────────────────────────────
let backtestChartInstance = null;

function renderBacktestChart(dates, actuals, predicted) {
    const ctx = document.getElementById('backtestChart').getContext('2d');

    if (backtestChartInstance) {
        backtestChartInstance.destroy();
    }

    backtestChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: dates,
            datasets: [
                {
                    label: 'Actual Price',
                    data: actuals,
                    borderColor: '#3b82f6',
                    backgroundColor: 'rgba(59,130,246,0.07)',
                    borderWidth: 2,
                    pointRadius: 0,
                    pointHoverRadius: 4,
                    fill: true,
                    tension: 0.2,
                    order: 2,
                },
                {
                    label: 'Model Prediction',
                    data: predicted,
                    borderColor: '#10b981',
                    backgroundColor: 'transparent',
                    borderWidth: 2,
                    borderDash: [6, 3],
                    pointRadius: 0,
                    pointHoverRadius: 4,
                    fill: false,
                    tension: 0.2,
                    order: 1,
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { intersect: false, mode: 'index' },
            plugins: {
                legend: {
                    display: true,
                    position: 'top',
                    labels: {
                        color: '#64748b',
                        usePointStyle: true,
                        pointStyle: 'circle',
                        padding: 20,
                        font: { size: 13, family: 'Inter' }
                    }
                },
                tooltip: {
                    backgroundColor: '#1e293b',
                    titleColor: '#f1f5f9',
                    bodyColor: '#94a3b8',
                    borderColor: '#334155',
                    borderWidth: 1,
                    padding: 12,
                    callbacks: {
                        label: (ctx) => ` ${ctx.dataset.label}: $${ctx.parsed.y.toFixed(2)}`
                    }
                }
            },
            scales: {
                x: {
                    grid: { display: false, drawBorder: false },
                    ticks: { color: '#64748b', maxTicksLimit: 8 }
                },
                y: {
                    grid: { color: 'rgba(226,232,240,0.5)', drawBorder: false },
                    ticks: {
                        color: '#64748b',
                        callback: (v) => '$' + v.toLocaleString('en-US', { minimumFractionDigits: 0 })
                    }
                }
            }
        }
    });
}
