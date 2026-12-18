const vm=require("node:vm"),fs=require("node:fs"),assert=require("node:assert");
const js=fs.readFileSync(__dirname+"/experiment.html","utf8").split("<script>")[1].split("</script>")[0];
const el={budget:{value:"0.5"},value:{},mixed:{},drift:{}};
vm.runInNewContext(js,{document:{getElementById:k=>el[k]}});
assert(el.mixed.innerHTML.includes("92.69%"));
assert(el.drift.innerHTML.includes("94.15%"));
for(let n=0;n<=200;n++){
 el.budget.value=String(n/100);el.budget.oninput();
 for(const k of ["mixed","drift"]){
  assert(!/undefined|NaN/.test(el[k].innerHTML));
  assert(el[k].innerHTML.includes("<svg"));
 }
}
assert(el.mixed.innerHTML.includes("94.48%"));
assert(el.drift.innerHTML.includes("94.51%"));
console.log("201 communication budgets passed");
