import hashlib
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PANDOC = '/opt/homebrew/bin/pandoc'
SOURCE = ROOT / 'manuscript.tex'
MAP = ROOT / 'SOURCE_MAP.json'
AUTHORS = ['Mishka Hota', 'Sathvik Loke', 'Aarav Shah', 'Sagar Raut', 'Adhrit Krishnamoorthy']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def argument(text, command):
    start = text.index('\\' + command + '{') + len(command) + 2
    depth = 1
    for end in range(start, len(text)):
        char = text[end]
        if char == '{' and (end == 0 or text[end - 1] != '\\'):
            depth += 1
        if char == '}' and (end == 0 or text[end - 1] != '\\'):
            depth -= 1
            if depth == 0:
                return text[start:end]
    raise ValueError('Unbalanced argument: ' + command)


def convert(text):
    result = subprocess.run([PANDOC, '--from=latex', '--to=gfm-tex_math_gfm+tex_math_dollars',
        '--wrap=none'], input=text, text=True, capture_output=True, check=True)
    return result.stdout.strip()


def main():
    source = SOURCE.read_text()
    source_map = json.loads(MAP.read_text())
    if source_map['manuscript_sha256'] != digest(SOURCE):
        raise RuntimeError('Rebuild SOURCE_MAP before exporting the revised manuscript')
    bibkeys = re.findall(r'\\bibitem\{([^}]+)\}', source)
    if len(bibkeys) != len(set(bibkeys)) or not bibkeys:
        raise RuntimeError('Missing or duplicate bibliography keys')
    numbers = {key: i + 1 for i, key in enumerate(bibkeys)}
    abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', source, re.S).group(1)
    title = argument(source, 'title')
    body = source[source.index(r'\section{Introduction}'):source.index(r'\end{document}')]
    body = r'\section*{Abstract}' + '\n' + abstract + '\n' + body
    citations = re.findall(r'\\cite\{([^}]+)\}', body)
    body = re.sub(r'\\cite\{([^}]+)\}',
                  lambda m: '[' + ', '.join(str(numbers[k.strip()]) for k in m.group(1).split(',')) + ']', body)
    environments = list(re.finditer(r'\\begin\{(table\*?|figure\*?)\}(.*?)\\end\{\1\}', body, re.S))
    labels = {}
    table_captions = {}
    counts = {'table': 0, 'figure': 0}
    romans = ('I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X')
    for match in environments:
        kind = match.group(1).rstrip('*')
        counts[kind] += 1
        label = argument(match.group(2), 'label')
        labels[label] = str(counts[kind]) if kind == 'figure' else romans[counts[kind] - 1]
        if match.group(1) == 'table':
            table_captions[labels[label]] = convert(argument(match.group(2), 'caption'))
    body = re.sub(r'\\ref\{([^}]+)\}', lambda m: labels[m.group(1)], body)
    body = re.sub(r'\\begin\{thebibliography\}\{[^}]*\}',
                  lambda _: r'\section*{References}' + '\n' + r'\begin{enumerate}', body)
    body = re.sub(r'\\bibitem\{[^}]+\}', lambda _: r'\item ', body)
    body = body.replace(r'\end{thebibliography}', r'\end{enumerate}')
    body = body.replace(r'\clearpage', '').replace(r'\balance', '')
    body = re.sub(r'\\IEEEtriggeratref\{\d+\}', '', body)
    body = re.sub(r'\\cmidrule(?:\([^)]*\))?\{[\d-]+\}', '', body)
    replacements = {}
    figure_paths = []
    for index, match in reversed(list(enumerate(re.finditer(
            r'\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}', body, re.S)))):
        content = match.group(1)
        label = argument(content, 'label')
        caption = convert(argument(content, 'caption'))
        image_name = re.search(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', content).group(1)
        image_path = 'assets/' + Path(image_name).with_suffix('.png').name
        if not (ROOT / image_path).is_file():
            raise RuntimeError('Missing current figure: ' + image_path)
        placeholder = f'FIGUREPLACEHOLDER{index}END'
        replacements[placeholder] = f'![Figure {labels[label]}]({image_path})\n\n**Figure {labels[label]}.** {caption}'
        figure_paths.append(image_path)
        body = body[:match.start()] + placeholder + '\n\n' + body[match.end():]
    table_matches = list(re.finditer(r'\\begin\{table\*\}(.*?)\\end\{table\*\}', body, re.S))
    if len(table_matches) != 1:
        raise RuntimeError('Expected one principal table')
    match = table_matches[0]
    content = match.group(1)
    label = argument(content, 'label')
    caption = convert(argument(content, 'caption'))
    note = content.split(r'\raggedright\footnotesize', 1)[1].strip()
    rows = source_map['principal_table']
    table = [f'**Table {labels[label]}. {caption}**', '',
        '| Evaluation | GLOBAL | Scalar | Free | Ridge | Termwise | Additive | HGB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        if len(row) != 8:
            raise RuntimeError('Principal table requires eight columns')
        table.append('| ' + str(row[0]) + ' | ' + ' | '.join(f'{float(v):.6f}' for v in row[1:]) + ' |')
    replacements['MAINRESULTSTABLEPLACEHOLDER'] = '\n'.join(table)
    body = body[:match.start()] + 'MAINRESULTSTABLEPLACEHOLDER\n\n' + note + body[match.end():]
    header = '# ' + title + '\n\n'
    header += 'Mishka Hota¹, Sathvik Loke²³, Aarav Shah¹, Sagar Raut¹², and Adhrit Krishnamoorthy¹\n\n'
    header += '¹ Neuqua Valley High School\n\n² Somn Labs\n\n³ Illinois Mathematics and Science Academy\n\n'
    header += 'Corresponding author: Sathvik Loke\n\n'
    text = header + convert(body) + '\n'
    for key, value in replacements.items():
        if text.count(key) != 1:
            raise RuntimeError('Missing or repeated replacement: ' + key)
        text = text.replace(key, value)
    text = text.replace(r'\begin{equation}', '').replace(r'\end{equation}', '')
    text = text.replace(r'\begin{align}', r'\begin{aligned}').replace(r'\end{align}', r'\end{aligned}')
    text = re.sub(r'\$\$(.*?)\$\$', lambda m: '\n\n$$\n' + m.group(1).strip() + '\n$$\n\n', text, flags=re.S)
    text = re.sub(r' \{#(?:tab:[^}]+|abstract[^}]*)\}', '', text)
    for label, caption in table_captions.items():
        text = text.replace('\n' + caption + '\n', '\n**Table ' + label + '. ' + caption + '**\n')
    if any(marker in text for marker in (r'\cite', r'\ref', 'thebibliography', '@@', 'PLACEHOLDER', '<figure', '<img', '<figcaption')):
        raise RuntimeError('Unconverted source markers')
    if re.search(r'</?(?:div|span|table|figure|img|figcaption)\b', text):
        raise RuntimeError('Unconverted HTML content')
    for item in citations:
        expected = '[' + ', '.join(str(numbers[k.strip()]) for k in item.split(',')) + ']'
        if expected not in text.replace('\\[', '[').replace('\\]', ']'):
            raise RuntimeError('Citation missing: ' + expected)
    for author in AUTHORS:
        if author not in source or author not in text:
            raise RuntimeError('Author missing: ' + author)
    for key in re.findall(r'\\section\*?\{([^}]+)\}', source):
        if key not in text:
            raise RuntimeError('Section missing: ' + key)
    for row in rows:
        for value in row[1:]:
            if f'{float(value):.6f}' not in text:
                raise RuntimeError('Principal table value missing')
    if len(figure_paths) != 3 or len(re.findall(r'!\[Figure \d+\]\(assets/[^)]+\.png\)', text)) != 3:
        raise RuntimeError('Three current figure embeds required')
    references = text.split('# References', 1)[1]
    if len(re.findall(r'^\d+\.\s+', references, re.M)) != len(bibkeys):
        raise RuntimeError('Bibliography conversion lost entries')
    if SOURCE.read_text() != source or json.loads(MAP.read_text()) != source_map:
        raise RuntimeError('Manuscript changed during export; rerun after the build')
    destination = ROOT / 'manuscript_editable.md'
    destination.write_text(text)
    receipt = {
        'source_sha256': digest(SOURCE), 'source_map_sha256': digest(MAP),
        'markdown_sha256': digest(destination), 'export_script_sha256': digest(__file__),
        'citation_occurrences': len(citations), 'bibliography_entries': len(bibkeys),
        'abstract_included': True, 'all_authors_included': True,
        'figure_paths': sorted(figure_paths),
        'figure_sha256': {path: digest(ROOT / path) for path in sorted(figure_paths)},
        'principal_table_rows': len(rows), 'principal_table_columns': 8,
        'conversion_exit_code': 0, 'pandoc': PANDOC,
    }
    (ROOT / 'editable_export_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'status': 'complete', 'references': len(bibkeys), 'figures': len(figure_paths),
                      'principal_table_rows': len(rows), 'source_sha256': receipt['source_sha256']}))


if __name__ == '__main__':
    main()
