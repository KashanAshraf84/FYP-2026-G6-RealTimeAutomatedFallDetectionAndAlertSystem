"use strict";
const toast = message => { const el=document.getElementById('toast'); if(el){el.textContent=message;el.hidden=false;clearTimeout(toast.t);toast.t=setTimeout(()=>el.hidden=true,7000);} };
try { if(localStorage.getItem('guardian-theme')==='dark') document.body.classList.add('dark'); } catch {}
document.getElementById('theme-toggle')?.addEventListener('click',()=>{document.body.classList.toggle('dark');try{localStorage.setItem('guardian-theme',document.body.classList.contains('dark')?'dark':'light');}catch{}});

// ---- sidebar: expand / collapse (remembered on this device; the class is set early in base.html)
(()=>{
 const button=document.getElementById('sidebar-toggle');if(!button)return;
 const root=document.documentElement,paint=()=>{const c=root.classList.contains('sidebar-collapsed');button.setAttribute('aria-expanded',String(!c));button.title=c?'Expand the sidebar':'Collapse the sidebar';};
 document.querySelectorAll('.sidebar nav a').forEach(a=>{if(!a.title)a.title=a.textContent.trim();});
 button.addEventListener('click',()=>{root.classList.toggle('sidebar-collapsed');try{localStorage.setItem('guardian-sidebar',root.classList.contains('sidebar-collapsed')?'collapsed':'open');}catch{}paint();});
 paint();
})();

const clock=document.getElementById('clock');if(clock){const tick=()=>clock.textContent=new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit',second:'2-digit'});tick();setInterval(tick,1000);}
document.getElementById('enable-notifications')?.addEventListener('click',async()=>{if(!('Notification'in window)){toast('Browser notifications are not supported.');return;}const p=await Notification.requestPermission();try{localStorage.setItem('guardian-notifications',p==='granted'?'yes':'no');}catch{}toast(p==='granted'?'Alerts enabled while the workspace is open.':'Browser permission was not granted.');});

/*
 * Alarm: a buzzer tone made with the Web Audio API (no sound file) when a new fall alert is recorded,
 * plus a toast. On by default; the bell button in the top bar turns it off/on for this device.
 * Browsers only allow sound after the user has clicked or typed on the site, so the bell pulses until then.
 * Alert IDs already announced are kept for this tab (sessionStorage) so a page change never repeats them.
 */
window.GuardianAlarm=(()=>{
 const KEY='guardian-alarm',SEEN='guardian-seen-alerts',SECONDS=6;
 let ctx=null,osc=null,until=0;
 const enabled=()=>{try{return localStorage.getItem(KEY)!=='off';}catch{return true;}};
 const button=document.getElementById('alarm-toggle');
 function audio(){const AC=window.AudioContext||window.webkitAudioContext;if(!AC)return null;if(!ctx){ctx=new AC();ctx.onstatechange=paint;}if(ctx.state==='suspended')ctx.resume().catch(()=>{});return ctx;}
 function paint(){
  if(!button)return;const on=enabled(),ready=!!ctx&&ctx.state==='running';
  button.textContent=on?'🔔':'🔕';button.setAttribute('aria-pressed',String(on));button.classList.toggle('needs-click',on&&!ready);
  button.title=!on?'Alarm sound is off. Click to turn it on.':ready?'Alarm sound is on. Click to turn it off.':'Alarm sound is on. Click anywhere on the page once so the browser allows sound.';
 }
 function silence(){try{osc?.stop();}catch{}osc=null;until=0;}
 /** Sound the buzzer for a few seconds. Returns false if sound is off or not yet allowed by the browser. */
 function ring(seconds=SECONDS){
  if(!enabled())return false;const c=audio();if(!c||c.state!=='running'){paint();return false;}
  const now=c.currentTime;if(now<until)return true;until=now+seconds;
  const gain=c.createGain(),o=c.createOscillator();o.type='square';gain.gain.value=0.0001;o.connect(gain);gain.connect(c.destination);
  for(let i=0;i*0.5<seconds;i++){const t=now+i*0.5;o.frequency.setValueAtTime(i%2?740:980,t);gain.gain.setValueAtTime(0.0001,t);gain.gain.exponentialRampToValueAtTime(0.22,t+0.02);gain.gain.setValueAtTime(0.22,t+0.36);gain.gain.exponentialRampToValueAtTime(0.0001,t+0.44);}
  o.start(now);o.stop(now+seconds);o.onended=()=>{if(osc===o)osc=null;};osc=o;return true;
 }
 const seen={
  ready(){try{return sessionStorage.getItem(SEEN)!==null;}catch{return false;}},
  get(){try{return new Set(JSON.parse(sessionStorage.getItem(SEEN))||[]);}catch{return new Set();}},
  add(ids){const s=this.get();ids.forEach(i=>s.add(Number(i)));try{sessionStorage.setItem(SEEN,JSON.stringify([...s].slice(-300)));}catch{}},
 };
 /** Announce alerts once: buzzer + toast. ids: incident IDs; o.camera: name; o.demo: labelled demo incident. Returns the new IDs. */
 function raise(ids,o={}){
  const known=seen.get(),fresh=ids.map(Number).filter(i=>!known.has(i));if(!fresh.length)return [];seen.add(fresh);
  const played=ring();
  toast((o.demo?'DEMO · ':'')+'⚠ FALL ALERT'+(o.camera?' · '+o.camera:'')+' · incident #'+fresh.join(', #')+(played?' · click to silence':enabled()?' · click anywhere to allow the alarm sound':''));
  return fresh;
 }
 const unlock=()=>{if(enabled())audio();paint();};
 ['pointerdown','keydown','touchstart'].forEach(t=>addEventListener(t,unlock,{capture:true,passive:true}));
 button?.addEventListener('click',()=>{const on=!enabled();try{localStorage.setItem(KEY,on?'on':'off');}catch{}if(on){audio();setTimeout(()=>ring(0.9),50);toast('Alarm sound on.');}else{silence();toast('Alarm sound off on this device.');}paint();});
 document.getElementById('toast')?.addEventListener('click',silence);
 if(enabled())audio(); // allowed straight away if the user already interacted with the site in this tab
 paint();
 return {raise,ring,silence,seen,enabled};
})();

let previousIds=null;
async function refresh(){
 try{
  const response=await fetch('/api/status/',{headers:{Accept:'application/json'}});if(!response.ok||response.redirected)throw Error('Session ended');const data=await response.json();
  const set=(id,value)=>{const e=document.getElementById(id);if(e)e.textContent=value;};
  set('kpi-cameras',data.cameras.filter(c=>c.status!=='offline').length+' / '+data.cameras.length);
  set('kpi-subjects',data.cameras.reduce((n,c)=>n+(c.result.predictions?.length||0),0));set('kpi-events',data.open_events);set('kpi-falls',data.falls_today);
  for(const c of data.cameras){const card=document.querySelector(`[data-camera="${c.id}"]`);if(!card)continue;card.querySelector('.camera-status').textContent=window.GuardianCapture?window.GuardianCapture.statusText(c.status,c.result):c.status.replace('_',' ').toUpperCase();card.querySelector('.camera-subjects').textContent=(c.result.predictions?.length||0)+' subjects';card.querySelector('.camera-message').textContent=c.status==='offline'?'Open source to begin monitoring':c.result.message||'Source telemetry connected';}
  const list=document.getElementById('alert-list');if(list&&data.alerts.length){list.replaceChildren();for(const e of data.alerts){const a=document.createElement('a');a.className='alert-item';a.href='/events/'+e.id+'/';const badge=document.createElement('span');badge.className='pill danger';badge.textContent=(e.demo?'DEMO · ':'')+'FALL';const h=document.createElement('h3');h.textContent=e.camera;const p=document.createElement('p');p.textContent=e.time+' · score '+e.confidence.toFixed(2);const action=document.createElement('span');action.textContent='Review incident →';a.append(badge,h,p,action);list.append(a);}}
  if(list&&!data.alerts.length){list.replaceChildren();const d=document.createElement('div');d.className='empty';const h=document.createElement('h3');h.textContent='Nothing awaiting review';const p=document.createElement('p');p.textContent='New incidents will appear here when an alert is recorded.';d.append(h,p);list.append(d);}
  // Alerts recorded anywhere (this tab, another tab or device, the server worker): buzzer + toast + browser notification.
  const alarm=window.GuardianAlarm;
  if(previousIds===null&&!alarm.seen.ready())alarm.seen.add(data.alerts.map(e=>e.id)); // first page of this tab: do not ring for old alerts
  for(const e of data.alerts)alarm.raise([e.id],{camera:e.camera,demo:e.demo});
  if(previousIds){for(const e of data.alerts){let enabled=false;try{enabled=localStorage.getItem('guardian-notifications')==='yes';}catch{}if(!e.demo&&!previousIds.has(e.id)&&enabled&&'Notification'in window&&Notification.permission==='granted'){const n=new Notification('GuardianAI: possible fall',{body:e.camera+' · review incident #'+e.id,tag:'guardian-'+e.id});n.onclick=()=>{window.focus();location.href='/events/'+e.id+'/';};}}}
  previousIds=new Set(data.alerts.map(e=>e.id));set('sync-label','Updated '+new Date().toLocaleTimeString());
 }catch{const el=document.getElementById('sync-label');if(el)el.textContent='Connection lost · displayed values may be stale';}
}
if(document.querySelector('.app-shell')){refresh();setInterval(refresh,3000);}
