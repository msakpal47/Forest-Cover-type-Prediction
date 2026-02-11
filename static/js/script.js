document.addEventListener('DOMContentLoaded', async () => {
    const form = document.getElementById('predict-form');
    const resultDiv = document.getElementById('prediction-result');
    const resultValue = document.getElementById('result-value');
    const resultDesc = document.getElementById('result-description');
    
    // Cover type descriptions
    const coverTypes = {
        1: "Spruce/Fir",
        2: "Lodgepole Pine",
        3: "Ponderosa Pine",
        4: "Cottonwood/Willow",
        5: "Aspen",
        6: "Douglas-fir",
        7: "Krummholz"
    };

    // Populate Soil Types (40)
    const soilSelect = document.getElementById('soil_idx');
    soilSelect.innerHTML = '';
    for (let i = 0; i < 40; i++) {
        const opt = document.createElement('option');
        opt.value = i;
        opt.textContent = `Soil Type ${i + 1}`;
        soilSelect.appendChild(opt);
    }

    // Load Metadata and Stats
    try {
        const response = await fetch('/api/metadata');
        const data = await response.json();
        
        if (data.metadata) {
            const accEl = document.getElementById('model-accuracy');
            const f1El = document.getElementById('macro-f1');
            if (accEl) accEl.textContent = (data.metadata.accuracy * 100).toFixed(1) + '%';
            if (f1El) f1El.textContent = (data.metadata.macro_f1 * 100).toFixed(1) + '%';
        }

        if (data.stats) {
            if (data.stats.error) {
                const totalSamplesEl = document.getElementById('total-samples');
                if (totalSamplesEl) {
                    totalSamplesEl.textContent = "Error";
                    totalSamplesEl.style.color = "#e74c3c";
                    totalSamplesEl.title = data.stats.error;
                }
                console.error("Stats error:", data.stats.error);
            } else if (data.stats.n_samples !== undefined) {
                const totalSamplesEl = document.getElementById('total-samples');
                if (totalSamplesEl) totalSamplesEl.textContent = (data.stats.n_samples / 1000).toFixed(0) + 'k';
                
                // Render Chart
                if (data.stats.class_distribution && data.stats.class_distribution.length > 0) {
                    const ctx = document.getElementById('distributionChart').getContext('2d');
                    new Chart(ctx, {
                        type: 'bar',
                        data: {
                            labels: data.stats.class_distribution.map(d => coverTypes[d.target] || d.target),
                            datasets: [{
                                label: 'Samples',
                                data: data.stats.class_distribution.map(d => d.cnt),
                                backgroundColor: 'rgba(45, 90, 39, 0.7)',
                                borderColor: 'rgba(45, 90, 39, 1)',
                                borderWidth: 1,
                                borderRadius: 5
                            }]
                        },
                        options: {
                            responsive: true,
                            maintainAspectRatio: false,
                            scales: {
                                y: { 
                                    beginAtZero: true, 
                                    grid: { color: 'rgba(0,0,0,0.03)' },
                                    ticks: { color: '#7f8c8d', font: { size: 10 } }
                                },
                                x: { 
                                    grid: { display: false },
                                    ticks: { color: '#2c3e50', font: { size: 10, weight: 'bold' } }
                                }
                            },
                            plugins: { 
                                legend: { display: false },
                                tooltip: {
                                    backgroundColor: '#2c3e50',
                                    titleFont: { size: 13 },
                                    bodyFont: { size: 12 },
                                    padding: 10,
                                    cornerRadius: 8
                                }
                            }
                        }
                    });
                } else {
                    // No data for chart
                    const ctx = document.getElementById('distributionChart').getContext('2d');
                    ctx.font = "14px Inter";
                    ctx.fillStyle = "#7f8c8d";
                    ctx.textAlign = "center";
                    ctx.fillText("No data available for chart", ctx.canvas.width/2, ctx.canvas.height/2);
                }

                // Set default values in form
                if (data.stats.feature_defaults) {
                    Object.keys(data.stats.feature_defaults).forEach(key => {
                        const el = document.getElementById(key);
                        if (el) el.value = Math.round(data.stats.feature_defaults[key]);
                    });
                }
            }
        }
    } catch (err) {
        console.error('Error loading metadata:', err);
    }

    // Handle Form Submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const btn = form.querySelector('.btn-predict');
        const btnText = btn.querySelector('span');
        const originalText = btnText.textContent;
        
        btnText.textContent = 'Analyzing...';
        btn.disabled = true;

        const formData = {};
        const inputs = form.querySelectorAll('input, select');
        inputs.forEach(input => {
            formData[input.id] = input.value;
        });

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(formData)
            });
            const result = await response.json();
            
            if (result.prediction) {
                resultValue.textContent = result.prediction;
                resultDesc.textContent = coverTypes[result.prediction] || "Unknown Type";
                resultDiv.classList.remove('hidden');
                resultDiv.scrollIntoView({ behavior: 'smooth' });
            } else if (result.error) {
                alert('Error: ' + result.error);
            }
        } catch (err) {
            alert('Failed to connect to server');
        } finally {
            btnText.textContent = originalText;
            btn.disabled = false;
        }
    });
});
