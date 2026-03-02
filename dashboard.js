(function () {
  const postureEl = document.getElementById("posture");
  const statusEl = document.getElementById("status");
  const reasonEl = document.getElementById("reason");
  const impactEl = document.getElementById("impact");
  const neckEl = document.getElementById("neck");
  const spineEl = document.getElementById("spine");
  const shoulderEl = document.getElementById("shoulder");
  const immobileEl = document.getElementById("immobile");
  const fpsEl = document.getElementById("fps");
  const connectionEl = document.getElementById("connection");
  const eventsEl = document.getElementById("events");
  const escalationsEl = document.getElementById("escalations");
  const profileNameEl = document.getElementById("profile-name");
  const rangeSelect = document.getElementById("range-select");

  let postureChart;
  let riskMinutesChart;
  let nightlyChart;

  function fmtDuration(totalSeconds) {
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    return `${minutes}m ${seconds}s`;
  }

  function ensureCharts() {
    if (!window.Chart || postureChart) {
      return;
    }
    postureChart = new Chart(document.getElementById("postureChart"), {
      type: "doughnut",
      data: { labels: [], datasets: [{ data: [] }] },
      options: { responsive: true, maintainAspectRatio: false }
    });
    riskMinutesChart = new Chart(document.getElementById("riskMinutesChart"), {
      type: "line",
      data: { labels: [], datasets: [{ label: "Risky Minutes", data: [], borderColor: "#0f6bcf", tension: 0.25 }] },
      options: { responsive: true, maintainAspectRatio: false }
    });
    nightlyChart = new Chart(document.getElementById("nightlyChart"), {
      type: "bar",
      data: { labels: [], datasets: [{ label: "Nightly Risk Count", data: [], backgroundColor: "#0fb198" }] },
      options: { responsive: true, maintainAspectRatio: false }
    });
  }

  function renderEvents(events) {
    if (!events || !events.length) {
      eventsEl.innerHTML = '<div class="event-empty">No risk events yet.</div>';
      return;
    }

    eventsEl.innerHTML = events
      .map((event) => {
        const ts = new Date(event.timestamp).toLocaleString();
        const syncStatus = event.synced_to_supabase ? "Synced" : "Local";
        const syncClass = event.synced_to_supabase ? "sync-ok" : "sync-local";
        return `
          <article class="event-item">
            <div class="event-head">
              <div class="event-time">${ts}</div>
              <div class="event-sync ${syncClass}">${syncStatus}</div>
            </div>
            <div class="title">${event.posture} | ${event.risk_reason}</div>
            <div class="impact">${event.medical_impact}</div>
          </article>
        `;
      })
      .join("");
  }

  function renderEscalations(items) {
    if (!items || !items.length) {
      escalationsEl.innerHTML = '<div class="event-empty">No escalations yet.</div>';
      return;
    }

    escalationsEl.innerHTML = items
      .map((event) => {
        const ts = new Date(event.timestamp).toLocaleString();
        const status = event.delivered ? "Delivered" : "Failed";
        const cssClass = event.delivered ? "sync-ok" : "sync-local";
        return `
          <article class="event-item">
            <div class="event-head">
              <div class="event-time">${ts}</div>
              <div class="event-sync ${cssClass}">${status}</div>
            </div>
            <div class="title">${event.posture} | ${event.risk_reason}</div>
            <div class="impact">Persisted ${event.persisted_seconds}s via ${event.channel}</div>
          </article>
        `;
      })
      .join("");
  }

  function updateCharts(payload) {
    ensureCharts();
    if (!postureChart || !riskMinutesChart || !nightlyChart) {
      return;
    }

    const postureEntries = Object.entries(payload.posture_distribution || {});
    postureChart.data.labels = postureEntries.map((item) => item[0]);
    postureChart.data.datasets[0].data = postureEntries.map((item) => item[1]);
    postureChart.update();

    riskMinutesChart.data.labels = payload.risk_minutes_series.labels || [];
    riskMinutesChart.data.datasets[0].data = payload.risk_minutes_series.values || [];
    riskMinutesChart.update();

    nightlyChart.data.labels = payload.nightly_risk_count.labels || [];
    nightlyChart.data.datasets[0].data = payload.nightly_risk_count.values || [];
    nightlyChart.update();
  }

  async function updateStatus() {
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      if (!response.ok) {
        throw new Error("status fetch failed");
      }
      const data = await response.json();
      const risk = data.risk;

      postureEl.textContent = data.posture;
      statusEl.textContent = risk.status;
      statusEl.classList.toggle("state-risk", risk.status === "Risky");
      statusEl.classList.toggle("state-ok", risk.status !== "Risky");
      reasonEl.textContent = risk.risk_reason;
      impactEl.textContent = risk.medical_impact;
      neckEl.textContent = `${risk.neck_angle} deg`;
      spineEl.textContent = `${risk.spine_deviation} deg`;
      shoulderEl.textContent = `${risk.shoulder_diff} px`;
      immobileEl.textContent = fmtDuration(risk.immobile_seconds);
      fpsEl.textContent = data.fps.toFixed(1);
      if (data.camera_signal_ok === false) {
        connectionEl.textContent = "Camera signal unavailable";
      } else {
        connectionEl.textContent = data.supabase_connected ? "Supabase connected" : "Local-only mode";
      }

      profileNameEl.textContent = `Profile: ${data.active_profile.name}`;

      renderEvents(data.recent_events);
      renderEscalations(data.recent_escalations);
    } catch (_error) {
      connectionEl.textContent = "Dashboard refresh failed";
    }
  }

  async function updateAnalytics() {
    const range = rangeSelect ? rangeSelect.value : "daily";
    try {
      const response = await fetch(`/api/analytics?range=${encodeURIComponent(range)}`, { cache: "no-store" });
      if (!response.ok) {
        throw new Error("analytics fetch failed");
      }
      const payload = await response.json();
      updateCharts(payload);
    } catch (_error) {
      // Keep last rendered charts if analytics call fails.
    }
  }

  if (rangeSelect) {
    rangeSelect.addEventListener("change", updateAnalytics);
  }

  updateStatus();
  updateAnalytics();
  setInterval(updateStatus, 1000);
  setInterval(updateAnalytics, 15000);
})();
