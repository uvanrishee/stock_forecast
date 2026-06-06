const API_BASE = 'http://localhost:5000/api';

// ── Live price state ──────────────────────────────────────────────────────
let livePriceInterval = null;
let livePricePaused   = false;
const LIVE_INTERVAL_MS = 30_000;   // refresh every 30 seconds
let livePrevPrice     = null;      // tracks previous price for flash direction

document.addEventListener('DOMContentLoaded', () => {
    // Navigation
    const navLinks = document.querySelectorAll('nav ul li a');
    const views = document.querySelectorAll('.view-section');

    navLinks.forEach(link => {
        link.addEventListener('click', (e) => {
            e.preventDefault();
            
            // Update active nav
            document.querySelectorAll('nav ul li').forEach(li => li.classList.remove('active'));
            link.parentElement.classList.add('active');
            
            // Show corresponding view
            const targetId = link.id.replace('nav-', 'view-');
            views.forEach(view => {
                if(view.id === targetId) {
                    view.classList.add('active');
                } else {
                    view.classList.remove('active');
                }
            });
            
            // Fetch extra data if needed based on view
            if(targetId === 'view-insights') {
                loadInsightsData();
            } else if(targetId === 'view-performance') {
                loadPerformanceData();
            }
        });
    });

    // Stock Selection
    const stockSelect = document.getElementById('stock-select');
    stockSelect.addEventListener('change', (e) => {
        const ticker = e.target.value;
        document.getElementById('chart-title').innerText = `${ticker} Historical Performance`;
        document.getElementById('prediction-results').style.display = 'none';
        loadStockData(ticker);
        loadIndicatorsData(ticker);
        loadInsightsData();
        loadPredictionHistory(ticker);

        // Reset live ticker for the new stock
        livePrevPrice = null;
        document.getElementById('live-ticker-symbol').innerText = ticker;
        fetchLivePrice(ticker);
    });

    // Initial Load
    loadStockData(stockSelect.value, '1y');
    loadIndicatorsData(stockSelect.value);
    loadInsightsData();
    loadPredictionHistory(stockSelect.value);

    // Predict Button
    document.getElementById('btn-predict').addEventListener('click', () => {
        const ticker = document.getElementById('stock-select').value;
        const activeHz = document.querySelector('.horizon-btn.active');
        const horizon = activeHz ? parseInt(activeHz.getAttribute('data-horizon')) : 7;
        predictNextClose(ticker, horizon);
    });

    // Horizon selector
    document.querySelectorAll('.horizon-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            document.querySelectorAll('.horizon-btn').forEach(b => b.classList.remove('active'));
            e.target.classList.add('active');
        });
    });

    // Time ranges
    const rangeBtns = document.querySelectorAll('.range-btn');
    rangeBtns.forEach(btn => {
        btn.addEventListener('click', (e) => {
            rangeBtns.forEach(b => b.classList.remove('active'));
            e.target.classList.add('active');
            
            const ticker = document.getElementById('stock-select').value;
            const period = e.target.getAttribute('data-range').toLowerCase();
            loadStockData(ticker, period);
        });
    });

    // ── Live price init ────────────────────────────────────────────────────
    const initialTicker = stockSelect.value;
    document.getElementById('live-ticker-symbol').innerText = initialTicker;
    fetchLivePrice(initialTicker);
    startLivePolling(initialTicker);

    document.getElementById('live-pause-btn').addEventListener('click', () => {
        const ticker = document.getElementById('stock-select').value;
        toggleLivePause(ticker);
    });
});

async function loadStockData(ticker, period='1y') {
    try {
        const res = await fetch(`${API_BASE}/history/${ticker}?period=${period}`);
        const data = await res.json();
        
        if (data && data.data) {
            const dates = data.data.map(d => d.date);
            const prices = data.data.map(d => d.close);
            renderMainChart(dates, prices);
        }
    } catch (err) {
        console.error("Error loading stock data:", err);
    }
}

async function predictNextClose(ticker, horizon = 7) {
    const btn = document.getElementById('btn-predict');
    btn.disabled = true;
    btn.innerText = 'Forecasting...';

    try {
        const res = await fetch(`${API_BASE}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ ticker, horizon })
        });

        const data = await res.json();

        if (data && !data.error) {
            // ── Metric cards ──────────────────────────────────────────────
            document.getElementById('val-current').innerText = `$${data.current_close.toFixed(2)}`;
            document.getElementById('val-predicted').innerText = `$${data.predicted_close.toFixed(2)}`;

            const diffEl = document.getElementById('val-diff');
            diffEl.innerText = `${data.difference > 0 ? '+' : ''}$${data.difference.toFixed(2)}`;
            diffEl.className = `metric-value ${data.difference > 0 ? 'positive' : 'negative'}`;

            const pctEl = document.getElementById('val-pct');
            pctEl.innerText = `${data.percentage_change > 0 ? '+' : ''}${data.percentage_change.toFixed(2)}%`;
            pctEl.className = `metric-value ${data.percentage_change > 0 ? 'positive' : 'negative'}`;

            document.getElementById('val-confidence').innerText = `${data.confidence}%`;

            const trendEl = document.getElementById('val-trend');
            trendEl.innerText = data.trend;
            trendEl.className = `metric-value indicator ${data.trend === 'Bullish' ? 'positive' : 'negative'}`;

            document.getElementById('prediction-results').style.display = 'grid';

            // ── Show legend & render forecast band on chart ────────────────
            const isBullish = data.difference > 0;
            const legendEl = document.getElementById('forecast-legend');
            if (legendEl) {
                legendEl.style.display = 'flex';
                // Update legend colors to match forecast direction
                const dot  = legendEl.querySelector('.legend-dot');
                const band = legendEl.querySelector('.legend-band');
                const lineColor = isBullish ? '#10b981' : '#ef4444';
                const fillColor = isBullish ? 'rgba(16,185,129,0.3)' : 'rgba(239,68,68,0.3)';
                if (dot)  dot.style.backgroundColor = lineColor;
                if (band) {
                    band.style.backgroundColor = fillColor;
                    band.style.borderColor     = lineColor;
                }
            }

            if (data.forecast && data.forecast.length > 0) {
                addForecastToChart(data.forecast, isBullish);
            }

            loadPredictionHistory(ticker);
        } else {
            alert(data.error || 'Failed to predict');
        }
    } catch (err) {
        console.error('Prediction error:', err);
    } finally {
        btn.disabled = false;
        btn.innerText = 'Predict';
    }
}

async function loadInsightsData() {
    const ticker = document.getElementById('stock-select').value;
    
    try {
        // Load attention
        const resAtt = await fetch(`${API_BASE}/attention/${ticker}`);
        const dataAtt = await resAtt.json();
        if (dataAtt && dataAtt.attention_weights) {
            renderAttentionChart(dataAtt.attention_weights);
        }
        
        // Load features
        const resFeat = await fetch(`${API_BASE}/feature-importance`);
        const dataFeat = await resFeat.json();
        if (dataFeat && dataFeat.features) {
            const list = document.getElementById('feature-list');
            list.innerHTML = '';
            dataFeat.features.forEach(f => {
                const li = document.createElement('li');
                li.innerHTML = `
                    <div style="width: 100%;">
                        <div style="display: flex; justify-content: space-between;">
                            <span>${f.name}</span>
                            <span style="color: var(--text-secondary)">${(f.importance * 100).toFixed(1)}%</span>
                        </div>
                        <div class="feature-bar" style="width: ${f.importance * 100}%"></div>
                    </div>
                `;
                list.appendChild(li);
            });
        }
    } catch (err) {
        console.error("Insights error:", err);
    }
}

async function loadPerformanceData() {
    const defaultTicker = document.getElementById('stock-select').value;

    try {
        const res  = await fetch(`${API_BASE}/metrics`);
        const data = await res.json();

        if (data) {
            // ── Metric cards ──────────────────────────────────────────────
            const container = document.getElementById('metrics-container');
            container.innerHTML = '';

            const metricsData = data.metrics || {};
            let dirAccuracy   = null;

            Object.keys(metricsData).forEach(model => {
                const m = metricsData[model];

                // Check for "not yet trained" placeholder
                if (m.MAE === null) {
                    const noteEl = document.getElementById('metrics-note');
                    if (noteEl) noteEl.textContent = '⚠ Run retrain.py to generate real metrics';
                    return;
                }

                const fields = [
                    { label: 'MAE',  value: `$${Number(m.MAE).toFixed(2)}` },
                    { label: 'RMSE', value: `$${Number(m.RMSE).toFixed(2)}` },
                    { label: 'R² Score', value: Number(m.R2).toFixed(4) },
                ];

                fields.forEach(({ label, value }) => {
                    const card = document.createElement('div');
                    card.className = 'metric-card';
                    card.innerHTML = `
                        <span class="metric-label">${label}</span>
                        <span class="metric-value highlight">${value}</span>
                    `;
                    container.appendChild(card);
                });

                if (m.Direction_Accuracy !== undefined && m.Direction_Accuracy !== null) {
                    dirAccuracy = m.Direction_Accuracy;
                }
            });

            // ── Direction Accuracy panel ──────────────────────────────────
            const daPanel = document.getElementById('dir-accuracy-panel');
            const daValue = document.getElementById('dir-accuracy-value');
            const daBar   = document.getElementById('dir-accuracy-bar');

            if (dirAccuracy !== null && daPanel) {
                daPanel.style.display = 'block';
                daValue.textContent   = `${dirAccuracy.toFixed(1)}%`;
                // Animate bar after a short delay so CSS transition fires
                setTimeout(() => { daBar.style.width = `${dirAccuracy}%`; }, 80);
                // Colour: green if ≥ 55%, amber if ≥ 45%, red otherwise
                if (dirAccuracy >= 55) {
                    daValue.style.color = 'var(--positive)';
                } else if (dirAccuracy >= 45) {
                    daValue.style.color = '#f59e0b';
                } else {
                    daValue.style.color = 'var(--negative)';
                }
            }

            // ── Loss curves (train + val) ─────────────────────────────────
            if (data.loss_curves) {
                const lc = data.loss_curves;
                // Support both old (transformer_loss/lstm_loss) and new (train_loss/val_loss) shapes
                const trainArr = lc.train_loss      || lc.transformer_loss || [];
                const valArr   = lc.val_loss        || lc.lstm_loss        || [];
                renderLossChart(lc.epochs, trainArr, valArr);
            }
        }
    } catch (err) {
        console.error('Performance loading error:', err);
    }

    // ── Backtest chart ────────────────────────────────────────────────────
    await loadBacktestChart(defaultTicker);

    // Wire up the backtest ticker selector
    const btSelect = document.getElementById('backtest-ticker-select');
    if (btSelect && !btSelect._wired) {
        btSelect._wired = true;
        btSelect.addEventListener('change', (e) => loadBacktestChart(e.target.value));
    }
}

async function loadBacktestChart(ticker) {
    const loading = document.getElementById('backtest-loading');
    if (loading) loading.style.display = 'block';

    try {
        const res  = await fetch(`${API_BASE}/backtest/${ticker}`);
        const data = await res.json();

        if (data && data.dates && data.actual) {
            renderBacktestChart(data.dates, data.actual, data.predicted);
        } else if (data.error) {
            console.warn('Backtest error:', data.error);
        }
    } catch (err) {
        console.error('Backtest fetch error:', err);
    } finally {
        if (loading) loading.style.display = 'none';
    }
}


async function loadIndicatorsData(ticker) {
    document.getElementById('indicators-results').innerHTML = '<span style="color: var(--text-secondary);">Loading indicators...</span>';
    try {
        const res = await fetch(`${API_BASE}/indicators/${ticker}`);
        const data = await res.json();
        if (data && !data.error) {
            let html = '';
            for (const [key, value] of Object.entries(data)) {
                html += `
                    <div class="metric-card">
                        <span class="metric-label">${key}</span>
                        <span class="metric-value">${value}</span>
                    </div>
                `;
            }
            document.getElementById('indicators-results').innerHTML = html;
        } else {
            document.getElementById('indicators-results').innerHTML = '<span style="color: var(--negative);">Failed to load indicators</span>';
        }
    } catch (err) {
        document.getElementById('indicators-results').innerHTML = '<span style="color: var(--negative);">Error loading indicators</span>';
    }
}

async function loadPredictionHistory(ticker) {
    const container = document.getElementById('prediction-history-results');
    if (!container) return;
    container.innerHTML = '<span style="color: var(--text-secondary);">Loading history...</span>';
    try {
        const res = await fetch(`${API_BASE}/prediction-history/${ticker}`);
        const data = await res.json();
        if (data && data.history && data.history.length > 0) {
            let html = '<div style="display: flex; flex-direction: column; gap: 8px;">';
            data.history.forEach((h) => {
                html += `
                    <div style="padding: 12px; border: 1px solid var(--border-color); display: flex; justify-content: space-between; align-items: center;">
                        <span style="color: var(--text-secondary); font-size: 12px;">${h.timestamp}</span>
                        <div style="display: flex; gap: 16px; align-items: center;">
                            <span style="font-weight: 500;">$${h.predicted_close.toFixed(2)}</span>
                            <span class="${h.trend === 'Bullish' ? 'positive' : 'negative'}" style="font-weight: 600; font-size: 14px;">${h.trend}</span>
                        </div>
                    </div>
                `;
            });
            html += '</div>';
            container.innerHTML = html;
        } else {
            container.innerHTML = '<span style="color: var(--text-secondary);">No predictions found for this asset.</span>';
        }
    } catch (err) {
        container.innerHTML = '<span style="color: var(--negative);">Error loading history</span>';
    }
}

// ── Live price helpers ────────────────────────────────────────────────────

async function fetchLivePrice(ticker) {
    try {
        const res  = await fetch(`${API_BASE}/live-price/${ticker}`);
        const data = await res.json();
        if (data.error) return;

        const priceEl   = document.getElementById('live-price');
        const changeEl  = document.getElementById('live-change');
        const highEl    = document.getElementById('live-high');
        const lowEl     = document.getElementById('live-low');
        const prevEl    = document.getElementById('live-prev');
        const updatedEl = document.getElementById('live-updated');

        // ── Price flash animation ─────────────────────────────────────────
        const direction = livePrevPrice === null ? null
                        : data.price > livePrevPrice ? 'up'
                        : data.price < livePrevPrice ? 'down'
                        : null;
        livePrevPrice = data.price;

        priceEl.textContent = `$${data.price.toLocaleString('en-US', {
            minimumFractionDigits: 2,
            maximumFractionDigits: 2
        })}`;

        if (direction) {
            const flashClass = direction === 'up' ? 'flash-up' : 'flash-down';
            priceEl.classList.add(flashClass);
            setTimeout(() => priceEl.classList.remove(flashClass), 1200);
        }

        // ── Change badge ──────────────────────────────────────────────────
        const isPos = data.change >= 0;
        const sign  = isPos ? '+' : '';
        changeEl.textContent = `${sign}$${data.change.toFixed(2)}  (${sign}${data.pct_change.toFixed(2)}%)`;
        changeEl.className   = `live-change ${isPos ? 'positive' : 'negative'}`;

        // ── Stats row ─────────────────────────────────────────────────────
        highEl.textContent = data.day_high  ? `$${data.day_high.toFixed(2)}`  : '—';
        lowEl.textContent  = data.day_low   ? `$${data.day_low.toFixed(2)}`   : '—';
        prevEl.textContent = `$${data.prev_close.toFixed(2)}`;

        // Show local time of last refresh
        const now = new Date();
        updatedEl.textContent = now.toLocaleTimeString([], {
            hour: '2-digit', minute: '2-digit', second: '2-digit'
        });

    } catch (err) {
        console.warn('Live price fetch failed:', err);
    }
}

function startLivePolling(ticker) {
    clearInterval(livePriceInterval);
    livePriceInterval = setInterval(() => {
        if (!livePricePaused) {
            fetchLivePrice(document.getElementById('stock-select').value);
        }
    }, LIVE_INTERVAL_MS);
}

function toggleLivePause(ticker) {
    livePricePaused = !livePricePaused;

    const badge     = document.getElementById('live-badge');
    const pauseIcon = document.getElementById('live-pause-icon');
    const playIcon  = document.getElementById('live-play-icon');
    const btn       = document.getElementById('live-pause-btn');

    if (livePricePaused) {
        badge.classList.add('paused');
        pauseIcon.style.display = 'none';
        playIcon.style.display  = 'block';
        btn.title = 'Resume auto-refresh';
    } else {
        badge.classList.remove('paused');
        pauseIcon.style.display = 'block';
        playIcon.style.display  = 'none';
        btn.title = 'Pause auto-refresh';
        // Immediately fetch on resume so the user doesn't wait 30s
        fetchLivePrice(document.getElementById('stock-select').value);
    }
}
