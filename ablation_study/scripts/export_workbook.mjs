import fs from 'node:fs/promises';
import path from 'node:path';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const directory = path.resolve(process.argv[2]);
const data = JSON.parse(await fs.readFile(path.join(directory, 'workbook_data.json'), 'utf8'));
const workbook = Workbook.create();
const previewDir = path.join(directory, '..', '..', 'cache', 'workbook_previews');
await fs.mkdir(previewDir, { recursive: true });
const specs = [
  ['Overall', data.summary, 'Source: summary.csv. Available observations only; blanks mean unavailable. Metrics are defined in METRICS.md.'],
  ['Paired differences', data.paired, 'Source: paired_bootstrap.csv. Variant minus A0; paired percentile bootstrap, 10,000 resamples, seed 42.'],
  ['Observations', data.observations, 'Source: per_recording.csv, derived from recorded inference JSON and independently sourced component annotations.']
];
for (const [name, rows, source] of specs) {
  const sheet = workbook.worksheets.add(name);
  const columns = Object.keys(rows[0] ?? {});
  if (!columns.length) throw new Error(`No data for ${name}`);
  const matrix = [columns, ...rows.map(row => columns.map(c => row[c] ?? null))];
  sheet.getRange('A1').values = [[source]];
  sheet.getRange('A1').format.font = { italic: true, size: 10, color: '#526777' };
  sheet.getRangeByIndexes(2, 0, matrix.length, columns.length).values = matrix;
  const used = sheet.getRangeByIndexes(2, 0, matrix.length, columns.length);
  used.format.font = { name: 'Calibri', size: 11, color: '#193844' };
  used.format.rowHeight = 22;
  used.format.columnWidth = 18;
  const header = sheet.getRangeByIndexes(2, 0, 1, columns.length);
  header.format.fill = '#214E57';
  header.format.font = { name: 'Calibri', size: 11, bold: true, color: '#FFFFFF' };
  header.format.wrapText = true;
  header.format.rowHeight = 48;
  for (let j = 0; j < columns.length; j++) {
    const column = sheet.getRangeByIndexes(3, j, rows.length, 1);
    if (columns[j] === 'mean_paired_difference' || columns[j] === 'generation') column.format.columnWidth = 30;
    if (columns[j] === 'metric') column.format.columnWidth = 36;
    if (['caption','unsupported_sound_labels'].includes(columns[j])) column.format.columnWidth = 65;
    if (columns[j] === 'category') column.format.columnWidth = 22;
    if (rows.some(r => typeof r[columns[j]] === 'number')) {
      column.setNumberFormat(['n','n_pairs','missing_results'].includes(columns[j]) ? '0' : '0.000');
    }
  }
  sheet.freezePanes.freezeRows(3);
  sheet.showGridLines = false;
}
workbook.recalculate();
for (const [name] of specs) {
  const inspected = await workbook.inspect({kind:'region',sheetId:name,range:'A3:H8',maxChars:2000});
  console.log(inspected.ndjson);
  const preview = await workbook.render({sheetName:name,range:'A3:H12',scale:1.5,format:'png'});
  await fs.writeFile(path.join(previewDir,name.replaceAll(' ','_')+'.png'),new Uint8Array(await preview.arrayBuffer()));
}
const errors = await workbook.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#NUM!',options:{useRegex:true,maxResults:10},maxChars:1500});
console.log(errors.ndjson);
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(path.join(directory,'ablation_results.xlsx'));
console.log('Saved actual-results workbook');
