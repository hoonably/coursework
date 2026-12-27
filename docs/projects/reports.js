const nav = document.querySelector('.reports nav');
const reports = [...nav.querySelectorAll('a')].map(link => {
  const id = link.dataset.project;
  const [number, part] = id.split('-');
  return { id, number, part, title: link.dataset.title, pdf: link.href };
});
const panel = document.querySelector('.reports section');
const viewer = panel.querySelector('iframe');
const parts = panel.querySelector('.parts');
const params = new URLSearchParams(location.search);
const initial = reports.find(report => report.id === (params.get('project') ?? '3')) ?? reports[0];

function button(text, report) {
  const control = document.createElement('button');
  control.type = 'button';
  control.textContent = text;
  control.value = report.id;
  control.addEventListener('click', () => {
    history.replaceState(null, '', '?project=' + report.id);
    show(report);
  });
  return control;
}

function show(report, page) {
  for (const tab of nav.children) {
    tab.setAttribute('aria-pressed', tab.value.split('-')[0] === report.number);
  }
  if (parts.dataset.number !== report.number) {
    parts.dataset.number = report.number;
    parts.replaceChildren(...reports.filter(item => item.number === report.number && item.part)
      .map(item => button('Part ' + item.part, item)));
  }
  for (const part of parts.children) part.setAttribute('aria-pressed', part.value === report.id);

  const title = 'Project ' + report.number + ' · ' + report.title;
  panel.querySelector('h2').textContent = title;
  viewer.title = title + (report.part ? ', part ' + report.part : '');
  const url = report.pdf + (/^[1-9]\d*$/.test(page) ? '#page=' + page : '');
  panel.querySelector('.original').href = url;
  panel.hidden = false;
  viewer.contentWindow.location.replace(url + (url.includes("#") ? "&" : "#") + "view=FitH");
}

// Keep the original PDF links available when JavaScript is disabled.
nav.replaceChildren(...reports.filter(item => !item.part || item.part === '1')
  .map(item => button('Project ' + item.number, item)));
show(initial, params.get('page'));
