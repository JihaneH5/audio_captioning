const charts = {};
window.renderChart = (id,labels,values,label,color) => {
  if(charts[id]){charts[id].destroy();delete charts[id];}
  const canvas=document.getElementById(id);canvas.parentElement.hidden=!labels.length||!window.Chart;
  if(!labels.length||!window.Chart)return;
  charts[id]=new Chart(canvas,{type:'bar',data:{labels,datasets:[{label,data:values,backgroundColor:color,borderRadius:5}]},options:{responsive:true,maintainAspectRatio:false,animation:false,plugins:{legend:{display:false}},scales:{y:{beginAtZero:true}}}});
};
