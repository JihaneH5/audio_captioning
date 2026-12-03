const charts = {};
window.renderChart = (id, labels, values, label, color) => {
  if (!window.Chart) return;
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart(document.getElementById(id), {type:'bar',data:{labels,datasets:[{label,data:values,backgroundColor:color,borderRadius:4}]},options:{responsive:true,animation:false,plugins:{legend:{display:false}},scales:{y:{beginAtZero:true}}}});
};
