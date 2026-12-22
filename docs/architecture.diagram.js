/* The architecture diagram in the README. Built with https://github.com/freddyp3/architecture-diagram-kit */
const DIAGRAM={
 title:'Docling cleanup pipeline',
 canvas:[1460,630], card:{w:290,h:74},
 nodes:{
  reports:{label:'Docling reports',        icon:'file',      x:205,  y:167},
  queue:  {label:'Redis job queue',        icon:'redis',     x:555,  y:167},
  worker: {label:'Parallel Celery workers',icon:'celery',    x:905,  y:167},
  db:     {label:'PostgreSQL',             icon:'postgresql',x:1255, y:167},
  figures:{label:'Filter figures',         icon:'image',     x:575,  y:357},
  caption:{label:'Link captions',          icon:'comment',   x:905,  y:357},
  tables: {label:'Merge tables',           icon:'merge',     x:1235, y:357},
  claude: {label:'Claude', tech:'optional',icon:'claude',    x:905,  y:533},
 },
 groups:{ clean:{label:'logistic regression', x:410, y:280, w:990, h:134} },
 edges:{
  send:   'M350 167H410',
  work:   'M700 167H760',
  save:   'M1050 167H1110',
  clean:  'M905 204V280',
  next1:  'M720 357H760',
  next2:  'M1050 357H1090',
  unsure: {d:'M905 414V496', label:'if unsure'},
  recover:{d:'M1255 130V70H555V130', label:'requeue after crash', kind:'failure'},
 },
 steps:[
  {at:['reports']}, {along:['send'],dur:.5}, {at:['queue']}, {along:['work'],dur:.5}, {at:['worker']},
  {along:['clean'],dur:.6}, {at:['clean','figures']}, {along:['next1'],dur:.4}, {at:['clean','caption']}, {along:['next2'],dur:.4}, {at:['clean','tables']},
  {along:['unsure'],dur:.6}, {at:['claude']},
  {along:['save'],dur:.5}, {at:['db']}, {along:['recover'],dur:1.2}, {at:['queue']},
 ],
 details:{},
};
