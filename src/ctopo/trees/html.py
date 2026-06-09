"""D3-based HTML renderer for ligand hierarchy trees.

This module turns a ligand hierarchy graph (typically produced by
`ctopo.trees.build.build_ligand_tree`) into an interactive HTML document.

The chemistry-aware work remains in the Python tree builder:
- grouping levels are defined by `build_ligand_tree`;
- node depictions are the SVG snippets already stored on graph nodes;
- ligand counts are read from `leaf_count`.

The renderer is only a presentation layer. It serializes the NetworkX tree into a
small D3-friendly JSON structure and embeds node SVGs as data URIs so the returned
HTML can be written to a single file.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import networkx as nx


_DEFAULT_ROOT_SVG = """<svg width="659" height="659" viewBox="0 0 659 659" fill="none" xmlns="http://www.w3.org/2000/svg">
<g clip-path="url(#clip0_234_2)">
<path d="M367.576 379.19L532.386 544" stroke="#1B1D24" stroke-width="20"/>
<path d="M422.513 434.127L532.386 544" stroke="#1B1D24" stroke-width="40"/>
<path d="M182.072 204.873C162.739 226.686 151 255.385 151 286.826C151 355.092 206.341 410.433 274.607 410.433C328.652 410.433 374.596 375.748 391.393 327.423" stroke="#1B1D24" stroke-width="20"/>
<path d="M234.733 208.635C230.538 210.692 226.48 211.72 222.559 211.719C218.609 211.66 215.053 210.659 211.891 208.717C208.758 206.69 206.262 203.78 204.402 199.987L191.297 173.268C189.409 169.418 188.636 165.663 188.979 162.002C189.38 158.312 190.779 154.917 193.179 151.816C195.55 148.657 198.833 146.048 203.028 143.991C207.28 141.906 211.352 140.907 215.244 140.994C219.165 140.995 222.678 141.981 225.783 143.951C228.945 145.893 231.47 148.789 233.359 152.639L220.43 158.98C219.19 156.451 217.527 154.879 215.443 154.262C213.415 153.616 211.109 153.928 208.523 155.196C205.937 156.464 204.25 158.111 203.462 160.138C202.731 162.136 202.986 164.399 204.226 166.927L217.33 193.646C218.542 196.117 220.176 197.704 222.231 198.407C224.316 199.024 226.651 198.698 229.237 197.43C231.823 196.162 233.481 194.529 234.212 192.531C234.972 190.447 234.746 188.17 233.534 185.699L246.463 179.358C248.323 183.151 249.067 186.92 248.695 190.667C248.352 194.328 246.995 197.738 244.624 200.897C242.282 203.97 238.985 206.549 234.733 208.635Z" fill="#D1D1D1"/>
<path d="M269.28 197.825L271.683 141.236L253.939 140.482L254.51 127.054L304.385 129.173L303.814 142.601L286.07 141.847L283.667 198.436L269.28 197.825Z" fill="#D1D1D1"/>
<path d="M319.942 208.985C315.812 206.8 312.624 204.136 310.377 200.992C308.161 197.792 306.937 194.357 306.706 190.687C306.562 186.991 307.478 183.275 309.453 179.542L323.37 153.236C325.345 149.503 327.887 146.684 330.994 144.78C334.187 142.849 337.716 141.928 341.578 142.017C345.471 142.049 349.483 143.158 353.612 145.342C357.798 147.557 360.972 150.25 363.132 153.42C365.379 156.564 366.574 159.984 366.718 163.68C366.949 167.35 366.076 171.052 364.101 174.785L350.184 201.091C348.209 204.824 345.624 207.657 342.431 209.587C339.324 211.491 335.824 212.427 331.931 212.395C328.125 212.336 324.128 211.199 319.942 208.985ZM325.778 197.953C328.324 199.3 330.563 199.652 332.496 199.009C334.516 198.34 336.169 196.789 337.456 194.357L351.373 168.051C352.69 165.562 353.07 163.338 352.514 161.378C351.958 159.419 350.378 157.751 347.776 156.374C345.174 154.997 342.906 154.63 340.973 155.273C339.04 155.915 337.415 157.481 336.099 159.97L322.182 186.276C320.895 188.708 320.514 190.933 321.041 192.949C321.653 194.938 323.232 196.606 325.778 197.953Z" fill="#D1D1D1"/>
<path d="M346.793 225.616L404.015 185.159L417.815 204.677C420.66 208.701 422.378 212.738 422.968 216.788C423.596 220.891 423.123 224.713 421.551 228.254C420.016 231.847 417.42 234.937 413.762 237.524C410.156 240.073 406.377 241.491 402.425 241.777C398.525 242.026 394.765 241.197 391.143 239.289C387.522 237.382 384.288 234.417 381.443 230.393L375.957 222.632L355.106 237.374L346.793 225.616ZM386.539 215.151L392.026 222.911C393.799 225.419 395.882 226.925 398.276 227.427C400.758 227.945 403.149 227.391 405.448 225.766C407.748 224.14 409.041 222.089 409.328 219.613C409.705 217.152 409.006 214.667 407.233 212.159L401.746 204.399L386.539 215.151Z" fill="#D1D1D1"/>
<path d="M362.18 281.156C361.982 276.489 362.673 272.392 364.252 268.865C365.896 265.336 368.244 262.546 371.296 260.495C374.414 258.505 378.083 257.42 382.303 257.241L412.037 255.978C416.257 255.799 419.973 256.57 423.185 258.291C426.463 260.073 429.039 262.654 430.912 266.034C432.849 269.411 433.917 273.433 434.115 278.101C434.316 282.833 433.594 286.931 431.947 290.396C430.367 293.922 428.018 296.68 424.9 298.67C421.848 300.722 418.212 301.837 413.992 302.016L384.259 303.279C380.039 303.459 376.289 302.657 373.011 300.875C369.799 299.153 367.224 296.604 365.287 293.227C363.417 289.912 362.381 285.888 362.18 281.156ZM374.649 280.627C374.771 283.504 375.597 285.615 377.128 286.959C378.725 288.365 380.898 289.009 383.648 288.892L413.381 287.629C416.194 287.51 418.307 286.716 419.718 285.246C421.128 283.777 421.771 281.572 421.647 278.631C421.522 275.689 420.694 273.546 419.164 272.202C417.633 270.858 415.461 270.245 412.648 270.365L382.914 271.628C380.165 271.745 378.053 272.539 376.578 274.011C375.17 275.544 374.527 277.749 374.649 280.627Z" fill="#D1D1D1"/>
</g>
<defs>
<clipPath id="clip0_234_2">
<rect width="659" height="659" fill="white"/>
</clipPath>
</defs>
</svg>"""


def _find_root(G: nx.DiGraph) -> int:
    roots = [n for n in G.nodes if G.in_degree(n) == 0]
    if len(roots) != 1:
        raise ValueError(f'expected exactly 1 root (in_degree==0), got {len(roots)}')
    return int(roots[0])


def _sorted_children(G: nx.DiGraph, nid: int) -> List[int]:
    kids = list(G.successors(nid))

    def kfun(x: int) -> Tuple[Any, ...]:
        sk = G.nodes[x].get('sort_key')
        if isinstance(sk, (list, tuple)):
            return tuple(sk)
        return (sk,)

    return sorted((int(k) for k in kids), key=kfun)


def _validate_tree(G: nx.DiGraph, root: int) -> None:
    if not nx.is_directed_acyclic_graph(G):
        raise ValueError('tree_to_html expects an acyclic directed graph')

    for n in G.nodes:
        if int(n) == int(root):
            continue
        if G.in_degree(n) != 1:
            raise ValueError('tree_to_html expects a tree (each node except root has exactly one parent)')


def _svg_data_uri(svg: str) -> str:
    data = base64.b64encode(svg.encode('utf-8')).decode('ascii')
    return f'data:image/svg+xml;base64,{data}'


def _image_data_uri_from_path(path: Union[str, Path]) -> str:
    p = Path(path)
    if not p.is_file():
        raise ValueError(f'root_image does not exist or is not a file: {p}')

    suffix = p.suffix.lower()
    media_types = {
        '.svg': 'image/svg+xml',
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.webp': 'image/webp',
    }
    media_type = media_types.get(suffix)
    if media_type is None:
        raise ValueError(
            "root_image must be an SVG, PNG, JPEG, or WebP file "
            f"(got {p.suffix!r})"
        )

    data = base64.b64encode(p.read_bytes()).decode('ascii')
    return f'data:{media_type};base64,{data}'


def _label_svg(label: str, width: int = 160, height: int = 96) -> str:
    safe = html.escape(str(label))
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect x="0" y="0" width="{width}" height="{height}" fill="#fff"/>
  <text x="{width / 2:g}" y="{height / 2:g}" text-anchor="middle" dominant-baseline="middle"
        font-family="system-ui, -apple-system, Segoe UI, Arial, sans-serif" font-size="18" font-weight="700" fill="#1B1D24">{safe}</text>
</svg>'''


def _denticity_svg(denticity: int, width: int = 659, height: int = 659) -> str:
    return f'''<svg width="{width}" height="{height}" viewBox="0 0 659 659" fill="none" xmlns="http://www.w3.org/2000/svg">
<rect width="659" height="659" fill="white"/>
<text x="329.5" y="300" text-anchor="middle" dominant-baseline="middle"
      font-family="system-ui, -apple-system, Segoe UI, Arial, sans-serif"
      font-size="260" font-weight="800" fill="#1B1D24">{int(denticity)}</text>
<text x="329.5" y="455" text-anchor="middle" dominant-baseline="middle"
      font-family="system-ui, -apple-system, Segoe UI, Arial, sans-serif"
      font-size="70" font-weight="800" letter-spacing="2" fill="#1B1D24">DENTICITY</text>
</svg>'''


def _node_type(attrs: dict[str, Any]) -> str:
    kind = str(attrs.get('kind', 'node'))
    level = attrs.get('level')

    if kind == 'root':
        return 'ctopo'
    if kind == 'denticity':
        return 'denticity'
    if kind == 'topo':
        return 'topo'
    if kind == 'ligand':
        return 'ligand'

    if kind == 'skeleton':
        flags = set()
        if isinstance(level, (list, tuple)):
            flags = {str(x).lower() for x in level[1:]}
        parts = ['skl']
        if 'da' in flags:
            parts.append('da')
        if 'bonds' in flags:
            parts.append('bonds')
        return '_'.join(parts)

    return kind


def _node_name(nid: int, attrs: dict[str, Any]) -> str:
    typ = _node_type(attrs)
    kind = str(attrs.get('kind', 'node'))

    if kind == 'root':
        return 'ctopo'

    if kind == 'denticity':
        label = str(attrs.get('label', ''))
        digits = ''.join(ch for ch in label if ch.isdigit())
        return f'denticity_{digits or nid}'

    if kind == 'ligand':
        source_id = attrs.get('source_id')
        if source_id is not None:
            return f'ligand_{source_id}'
        source_index = attrs.get('source_index')
        if source_index is not None:
            return f'ligand_{source_index}'
        return f'ligand_{nid}'

    return f'{typ}_{nid}'


def _node_image(attrs: dict[str, Any]) -> str:
    svg = attrs.get('svg')
    if isinstance(svg, str) and svg.strip():
        return _svg_data_uri(svg)

    if str(attrs.get('kind', '')) == 'denticity':
        label = str(attrs.get('label', ''))
        digits = ''.join(ch for ch in label if ch.isdigit())
        if digits:
            return _svg_data_uri(_denticity_svg(int(digits)))

    return _svg_data_uri(_label_svg(str(attrs.get('label') or attrs.get('kind') or 'node')))


def _tree_to_d3_data(G: nx.DiGraph, nid: int) -> dict[str, Any]:
    attrs = dict(G.nodes[nid])
    kind = str(attrs.get('kind', 'node'))
    label = str(attrs.get('label', kind))
    count = int(attrs.get('leaf_count', attrs.get('count', 0)) or 0)

    data: dict[str, Any] = {
        'name': _node_name(nid, attrs),
        'type': _node_type(attrs),
        'label': label,
        'count': count,
        'image': _node_image(attrs),
    }

    smiles = attrs.get('smiles')
    if smiles is not None:
        data['smiles'] = str(smiles)

    if kind == 'ligand':
        source_id = attrs.get('source_id')
        source_index = attrs.get('source_index')
        ligand_id = source_id if source_id is not None else source_index
        data['ligand_id'] = str(ligand_id if ligand_id is not None else nid)

    children = [_tree_to_d3_data(G, c) for c in _sorted_children(G, nid)]
    if children:
        data['children'] = children

    return data


def tree_to_html(
    G: nx.DiGraph,
    root: Optional[int] = None,
    title: str = 'cTopo ligand tree',
    max_children_visible: int = 5,
    child_item_height_px: int = 120,
    open_root: bool = True,
    width: int = 1440,
    height: int = 1200,
    d3_url: str = 'https://d3js.org/d3.v7.min.js',
    root_image: Optional[Union[str, Path]] = None,
) -> str:
    """Render a ligand tree into a D3-based interactive HTML document.

    Args:
        G:
            A directed acyclic graph representing a tree. Typically produced by
            `ctopo.trees.build.build_ligand_tree`.
        root:
            Optional explicit root node id. If None, the unique node with in-degree
            0 is used.
        title:
            HTML document title and page heading.
        max_children_visible:
            Maximum number of child nodes shown in a branch before D3 scrollbars
            are used.
        child_item_height_px:
            Approximate child item height. Kept for API compatibility and used as
            the base vertical spacing for compact nodes.
        open_root:
            If True, the root's first level is visible on load.
        width:
            SVG viewport width in pixels.
        height:
            Initial SVG viewport height in pixels.
        d3_url:
            URL for the D3 library.
        root_image:
            Optional image file used for the root node. SVG is recommended; PNG,
            JPEG, and WebP are also supported. The image is embedded into the
            returned HTML as a data URI.

    Returns:
        A complete HTML document as a string.

    Raises:
        ValueError: if the graph is not a DAG, does not have exactly one root, or
            is not tree-like (some nodes have multiple parents).
    """
    if root is None:
        root = _find_root(G)
    root = int(root)
    _validate_tree(G, root)

    data = _tree_to_d3_data(G, root)
    if root_image is not None:
        data['image'] = _image_data_uri_from_path(root_image)
    else:
        data['image'] = _svg_data_uri(_DEFAULT_ROOT_SVG)

    data_json = json.dumps(data, ensure_ascii=False)
    safe_data_json = (
        data_json
        .replace('&', '\\u0026')
        .replace('<', '\\u003c')
        .replace('>', '\\u003e')
    )
    safe_title = html.escape(title)
    max_visible = max(1, int(max_children_visible))
    base_node_height = max(80, int(child_item_height_px))
    initial_open = 'true' if open_root else 'false'

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{safe_title}</title>
<style>
  body {{
    margin: 0;
    background: #fff;
    color: #1B1D24;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
    text-align: center;
  }}
  h2 {{
    margin: 18px 16px 8px;
    font-size: 20px;
    line-height: 1.25;
  }}
  svg.ctopo-tree {{
    display: block;
    margin: 0 auto;
  }}
  .link {{
    fill: none;
    stroke: var(--ctopo-tree-stroke);
    stroke-width: var(--ctopo-tree-stroke-width);
  }}
  :root {{
    --ctopo-tree-stroke: #d8d8d8;
    --ctopo-tree-stroke-width: 1.5px;
  }}
  .node .cell-frame {{
    fill: none;
    pointer-events: none;
    stroke: var(--ctopo-tree-stroke);
    stroke-width: var(--ctopo-tree-stroke-width);
  }}
  .node .cell-bg {{
    fill: #fff;
    pointer-events: none;
  }}
  .node image {{
    cursor: pointer;
  }}
  .tooltip {{
    pointer-events: none;
  }}
  .tooltip rect {{
    fill: #FAFAFA;
    stroke: #E2E2E2;
    stroke-width: 1;
    rx: 6;
    ry: 6;
  }}
  .tooltip text {{
    font: 14px/1.3 system-ui, -apple-system, Segoe UI, Arial, sans-serif;
    fill: #1B1D24;
  }}
  .scrollbar rect.track {{
    fill: #eee;
    rx: 3;
    ry: 3;
  }}
  .scrollbar rect.thumb {{
    fill: #8e8e8e;
    cursor: ns-resize;
    rx: 5;
    ry: 5;
  }}
  .scrollbar text.progress {{
    font: 12px/1.2 system-ui, -apple-system, Segoe UI, Arial, sans-serif;
    fill: #333;
    dominant-baseline: middle;
    user-select: none;
  }}
  .node .ligand-badge rect {{
    fill: #87898B;
    opacity: .9;
    rx: 10;
    ry: 10;
  }}
  .node .ligand-badge text {{
    fill: #fff;
    font: 13px/1.2 system-ui, -apple-system, Segoe UI, Arial, sans-serif;
    font-weight: 700;
  }}
  .node .ligand-badge.clickable {{
    cursor: pointer;
  }}
  .node .ligand-badge.disabled rect {{
    opacity: .45;
  }}
  .modal-overlay {{
    position: fixed;
    inset: 0;
    display: none;
    align-items: center;
    justify-content: center;
    background: rgba(27,29,36,.4);
    z-index: 9999;
  }}
  .modal {{
    width: 640px;
    min-width: 640px;
    max-width: calc(100vw - 40px);
    height: 420px;
    min-height: 280px;
    max-height: calc(100vh - 40px);
    resize: vertical;
    overflow: hidden;
    background: #fff;
    border: 1px solid #ddd;
    border-radius: 14px;
    box-shadow: 0 10px 30px rgba(27,29,36,.25);
    display: flex;
    flex-direction: column;
  }}
  .modal-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 16px;
    border-bottom: 1px solid #eee;
  }}
  .modal-header h3 {{
    margin: 0;
    font-size: 16px;
    font-weight: 700;
  }}
  .modal-header button {{
    border: none;
    background: transparent;
    font-size: 20px;
    line-height: 1;
    padding: 6px 8px;
    cursor: pointer;
    border-radius: 8px;
  }}
  .modal-header button:hover {{
    background: #f3f3f3;
  }}
  .modal-body {{
    padding: 14px 16px;
    overflow: auto;
    text-align: left;
    font: 14px/1.4 system-ui, -apple-system, Segoe UI, Arial, sans-serif;
    color: #1B1D24;
    flex: 1 1 auto;
  }}
  .ligands-table {{
    width: 100%;
    border-collapse: collapse;
  }}
  .ligands-table th,
  .ligands-table td {{
    padding: 6px 8px;
    border-bottom: 1px dashed #eee;
    text-align: left;
  }}
  .ligands-table th.no,
  .ligands-table td.no {{
    width: 48px;
    text-align: right;
  }}
  .ligands-table th.id,
  .ligands-table td.id {{
    width: 120px;
  }}
  .ligands-table td.id {{
    font-weight: 700;
  }}
  .ligands-table td.img img {{
    height: 128px;
    display: block;
    cursor: zoom-in;
    transition: height 120ms ease;
  }}
  .ligands-table td.img img.zoomed {{
    height: 320px;
    max-height: calc(100vh - 320px);
    cursor: zoom-out;
  }}
</style>
</head>
<body>
<h2>{safe_title}</h2>
<svg class="ctopo-tree" width="{int(width)}" height="{int(height)}"></svg>
<div id="modalOverlay" class="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="modalTitle">
  <div class="modal" role="document">
    <div class="modal-header">
      <h3 id="modalTitle">Details</h3>
      <button id="modalClose" aria-label="Close pop-up">&times;</button>
    </div>
    <div id="modalBody" class="modal-body"></div>
  </div>
</div>
<script id="ctopoTreeData" type="application/json">{safe_data_json}</script>
<script src="{html.escape(d3_url)}"></script>
<script>
(function() {{
  const MAX_VISIBLE = {max_visible};
  const PAD_Y = 16;
  const H_BASE = 220;
  const H_PAD = 20;
  const LABEL_SPACE = 20;
  const TOP_GAP = 50;
  const EXTRA_PADDING = 50;
  const BRANCH_GAP = 24;
  const SCROLL_TRACK_W = 8;
  const SCROLL_GAP_X = 8;
  const THUMB_MIN_H = 24;
  const BASE_NODE_HEIGHT = {base_node_height};
  const CELL_SIZE = Math.max(120, BASE_NODE_HEIGHT);
  const COMPACT_CELL_SIZE = Math.max(84, Math.round(CELL_SIZE * 0.75));
  const OPEN_ROOT = {initial_open};
  const LEFT_MARGIN = 120;
  const TOP_MARGIN = 50;

  const data = JSON.parse(document.getElementById('ctopoTreeData').textContent);
  const svg = d3.select('svg.ctopo-tree');
  const BASE_HEIGHT = +svg.attr('height');
  const width = +svg.attr('width');
  let currHeight = BASE_HEIGHT;
  let heightFreeze = null;

  const g = svg.append('g').attr('transform', `translate(${{LEFT_MARGIN}},${{TOP_MARGIN}})`);
  const scrollbarsLayer = g.append('g').attr('class', 'scrollbars-layer');
  const treeLayout = d3.tree().size([currHeight - 200, width - LEFT_MARGIN - 50]);
  const root = d3.hierarchy(data);
  root.x0 = currHeight / 2 - 100;
  root.y0 = 0;

  let nextNodeId = 0;

  const overlay = document.getElementById('modalOverlay');
  const modalTitle = document.getElementById('modalTitle');
  const modalBody = document.getElementById('modalBody');
  const modalClose = document.getElementById('modalClose');

  modalBody.addEventListener('click', event => {{
    const img = event.target.closest('img[data-ligand-id]');
    if (img) img.classList.toggle('zoomed');
  }});
  modalBody.addEventListener('keydown', event => {{
    if ((event.key === 'Enter' || event.key === ' ') && event.target?.matches('img[data-ligand-id]')) {{
      event.preventDefault();
      event.target.classList.toggle('zoomed');
    }}
  }});
  modalClose.addEventListener('click', closeModal);
  overlay.addEventListener('click', event => {{
    if (event.target === overlay) closeModal();
  }});
  window.addEventListener('keydown', event => {{
    if (event.key === 'Escape') closeModal();
  }});

  function openModal(title, bodyHtml) {{
    modalTitle.textContent = title;
    modalBody.innerHTML = bodyHtml;
    overlay.style.display = 'flex';
  }}

  function closeModal() {{
    overlay.style.display = 'none';
  }}

  const tooltip = svg.append('g').attr('class', 'tooltip').style('display', 'none');
  const tooltipRect = tooltip.append('rect').attr('width', 10).attr('height', 10);
  const tooltipText = tooltip.append('text').attr('x', 8).attr('y', 18);
  const TOOLTIP_PAD_X = 12;
  const TOOLTIP_PAD_Y = 5;

  function displayLabel(d) {{
    const labels = {{
      topo: 'topology',
      skl_da: 'skeleton · da',
      skl_bonds_da: 'skeleton · da · bonds',
      skl_da_bonds: 'skeleton · da · bonds',
    }};
    const type = nodeType(d);
    if (labels[type]) return labels[type];

    const raw = d.data.label || d.data.name || '';
    if (type === 'denticity') {{
      const digits = String(raw).match(/\\d+/);
      return digits ? `da: ${{digits[0]}}` : 'da';
    }}
    if (raw === 'topo') return 'topology';
    if (raw === 'skeleton+DA') return 'skeleton · da';
    if (raw === 'skeleton+bonds+DA' || raw === 'skeleton+DA+bonds') return 'skeleton · da · bonds';
    return d.data.label || d.data.name || '';
  }}

  function showTooltip(label, event) {{
    if (!label) return hideTooltip();
    tooltipText.text(label);
    const bbox = tooltipText.node().getBBox();
    tooltipRect
      .attr('width', bbox.width + TOOLTIP_PAD_X * 2)
      .attr('height', bbox.height + TOOLTIP_PAD_Y * 2);
    tooltipText
      .attr('x', TOOLTIP_PAD_X)
      .attr('y', TOOLTIP_PAD_Y + bbox.height * 0.82);
    moveTooltip(event);
    tooltip.style('display', 'block');
  }}

  function moveTooltip(event) {{
    if (tooltip.style('display') === 'none') return;
    const [mx, my] = d3.pointer(event, svg.node());
    const w = +tooltipRect.attr('width');
    const h = +tooltipRect.attr('height');
    const svgW = +svg.attr('width');
    let tx = mx + 14;
    let ty = my + 14;
    if (tx + w > svgW - 4) tx = mx - w - 14;
    if (ty + h > currHeight - 4) ty = my - h - 14;
    tooltip.attr('transform', `translate(${{tx}},${{ty}})`);
  }}

  function hideTooltip() {{
    tooltip.style('display', 'none');
  }}

  function nodeType(d) {{
    return d?.data?.type || '';
  }}

  function isLargeNode(d) {{
    return ['topo', 'skl', 'skl_bonds', 'skl_da', 'skl_da_bonds'].includes(nodeType(d));
  }}

  function nodeWidth(d) {{
    if (nodeType(d) === 'ctopo' || nodeType(d) === 'denticity') return COMPACT_CELL_SIZE;
    return CELL_SIZE;
  }}

  function nodeHeight(d) {{
    if (nodeType(d) === 'ctopo' || nodeType(d) === 'denticity') return COMPACT_CELL_SIZE;
    return CELL_SIZE;
  }}

  function isCtopoLevel(d) {{
    return d.depth === 0 || nodeType(d) === 'ctopo';
  }}

  function isDenticityLevel(d) {{
    const kids = allKids(d);
    return kids.length > 0 && kids.every(c => nodeType(c) === 'denticity');
  }}

  function imgExtents(d) {{
    const half = nodeHeight(d) / 2;
    return {{ top: half, bottom: half }};
  }}

  function allKids(node) {{
    return node ? (node._allChildren || node.children || node._children || []) : [];
  }}

  function ensureAllChildren(d) {{
    if (!d._allChildren) {{
      if (d.children) d._allChildren = d.children.slice();
      else if (d._children) d._allChildren = d._children.slice();
    }}
    if (d.childIndex == null) d.childIndex = 0;
  }}

  function isLigandNode(n) {{
    return !!n && nodeType(n) === 'ligand';
  }}

  function hasOnlyLigandChildren(d) {{
    const kids = d._allChildren || d.children || d._children || [];
    return kids.length > 0 && kids.every(isLigandNode);
  }}

  function setVisibleChildren(d) {{
    ensureAllChildren(d);
    if (!d._allChildren || d._allChildren.length === 0 || hasOnlyLigandChildren(d)) {{
      d.children = null;
      return;
    }}
    if (isDenticityLevel(d)) {{
      d.childIndex = 0;
      d.children = d._allChildren.slice();
      return;
    }}
    const total = d._allChildren.length;
    const maxStart = Math.max(0, total - MAX_VISIBLE);
    d.childIndex = Math.min(Math.max(0, d.childIndex || 0), maxStart);
    d.children = d._allChildren.slice(d.childIndex, d.childIndex + MAX_VISIBLE);
  }}

  function collapse(d) {{
    if (!d._allChildren) {{
      if (d.children) d._allChildren = d.children.slice();
      else if (d._children) d._allChildren = d._children.slice();
    }}
    if (d._allChildren && d._allChildren.length) {{
      d._children = d._allChildren.slice();
    }} else if (d.children) {{
      d._children = d.children.slice();
      d._allChildren = d._children.slice();
    }}
    d.children = null;
    d.childIndex = 0;
    if (d._children) d._children.forEach(collapse);
  }}

  function computeDepthX(nodes) {{
    const maxDepth = d3.max(nodes, n => n.depth) || 0;
    const maxLeft = Array(maxDepth + 1).fill(0);
    const maxRight = Array(maxDepth + 1).fill(0);
    for (const n of nodes) {{
      const depth = n.depth;
      maxLeft[depth] = Math.max(maxLeft[depth], nodeWidth(n) / 2);
      maxRight[depth] = Math.max(maxRight[depth], nodeWidth(n) / 2);
    }}
    const yDepth = [0];
    for (let depth = 1; depth <= maxDepth; depth++) {{
      yDepth[depth] = yDepth[depth - 1] + Math.max(H_BASE, maxRight[depth - 1] + maxLeft[depth] + H_PAD);
    }}
    return yDepth;
  }}

  function computeDisplayShifts(nodes) {{
    const byDepth = d3.group(nodes, n => n.depth);
    nodes.forEach(n => {{
      n._shift = n.parent ? n.parent._shift : 0;
      n.displayX = n.x + (n.parent ? n.parent._shift : 0);
    }});
    for (const depth of Array.from(byDepth.keys()).sort((a, b) => a - b)) {{
      const column = byDepth.get(depth).slice();
      column.sort((a, b) => (a.x + (a.parent ? a.parent._shift : 0)) - (b.x + (b.parent ? b.parent._shift : 0)));
      let prevBottom = -Infinity;
      let prevParent = null;
      for (const n of column) {{
        const inherited = n.parent ? n.parent._shift : 0;
        const {{ top, bottom }} = imgExtents(n);
        const baseCenter = n.x + inherited;
        const branchPad = prevParent && prevParent !== n.parent ? BRANCH_GAP : 0;
        const neededCenter = Math.max(baseCenter, prevBottom + PAD_Y + branchPad + top);
        const localExtra = neededCenter - baseCenter;
        n._shift = inherited + localExtra;
        n.displayX = n.x + n._shift;
        prevBottom = n.displayX + bottom;
        prevParent = n.parent;
      }}
    }}
  }}

  function resizeSvgToContent(nodes) {{
    if (heightFreeze != null) {{
      const target = Math.max(BASE_HEIGHT, heightFreeze);
      if (target !== currHeight) {{
        svg.attr('height', target);
        currHeight = target;
        return true;
      }}
      return false;
    }}
    let minTop = Infinity;
    let maxBottom = -Infinity;
    for (const d of nodes) {{
      const {{ top, bottom }} = imgExtents(d);
      minTop = Math.min(minTop, d.displayX - top);
      maxBottom = Math.max(maxBottom, d.displayX + bottom + LABEL_SPACE);
    }}
    const needed = Math.ceil(Math.max(0, maxBottom - minTop) + TOP_GAP + EXTRA_PADDING);
    const target = Math.max(BASE_HEIGHT, needed);
    if (target !== currHeight) {{
      svg.attr('height', target);
      currHeight = target;
      return true;
    }}
    return false;
  }}

  function isScrollable(node) {{
    return node &&
      !node._suppressScrollbar &&
      !isDenticityLevel(node) &&
      node.children &&
      node._allChildren &&
      !hasOnlyLigandChildren(node) &&
      node._allChildren.length > MAX_VISIBLE;
  }}

  class ScrollbarManager {{
    constructor(layer) {{
      this.layer = layer;
      this.map = new Map();
    }}
    ensure(parent) {{
      const id = parent.id;
      if (this.map.has(id)) {{
        this.map.get(id).parent = parent;
        return this.map.get(id);
      }}
      const group = this.layer.append('g').attr('class', 'scrollbar').attr('data-for', id);
      const track = group.append('rect').attr('class', 'track');
      const thumb = group.append('rect').attr('class', 'thumb');
      const progress = group.append('text').attr('class', 'progress').attr('text-anchor', 'start');
      const rec = {{ group, track, thumb, progress, parent }};
      this.map.set(id, rec);
      thumb.call(d3.drag().on('drag', event => this.dragTo(event, rec)));
      track.on('mousedown', event => this.jumpTo(event, rec));
      return rec;
    }}
    remove(parent) {{
      const rec = this.map.get(parent.id);
      if (rec) {{
        rec.group.remove();
        this.map.delete(parent.id);
      }}
    }}
    removeDescendantsOf(node) {{
      const toDelete = [];
      for (const [id, rec] of this.map) {{
        let cur = rec.parent.parent;
        while (cur) {{
          if (cur === node) {{
            toDelete.push(id);
            break;
          }}
          cur = cur.parent;
        }}
      }}
      toDelete.forEach(id => {{
        this.map.get(id).group.remove();
        this.map.delete(id);
      }});
    }}
    updateAll(nodes) {{
      const parents = (nodes || []).filter(isScrollable);
      const keep = new Set(parents.map(p => p.id));
      parents.forEach(p => this.updateFor(p));
      for (const [id, rec] of this.map) {{
        if (!keep.has(id)) {{
          rec.group.remove();
          this.map.delete(id);
        }}
      }}
    }}
    updateFor(parent) {{
      if (!isScrollable(parent)) {{
        this.remove(parent);
        return;
      }}
      const rec = this.ensure(parent);
      const kids = parent.children || [];
      if (!kids.length) {{
        this.remove(parent);
        return;
      }}
      const colY = kids[0].y;
      const maxRight = d3.max(kids, k => nodeWidth(k) / 2) || 0;
      const ymin = d3.min(kids, k => k.displayX - nodeHeight(k) / 2 - 8);
      const ymax = d3.max(kids, k => k.displayX + nodeHeight(k) / 2 + 8);
      const trackY = ymin;
      const trackH = Math.max(24, ymax - ymin);
      const trackX = colY + maxRight + SCROLL_GAP_X;
      rec.track.attr('x', trackX).attr('y', trackY).attr('width', SCROLL_TRACK_W).attr('height', trackH);

      ensureAllChildren(parent);
      const total = parent._allChildren.length;
      const visible = Math.min(MAX_VISIBLE, total);
      const maxStart = Math.max(0, total - MAX_VISIBLE);
      const start = Math.min(Math.max(0, parent.childIndex || 0), maxStart);
      const thumbH = Math.max(THUMB_MIN_H, trackH * (visible / total));
      const travel = Math.max(1, trackH - thumbH);
      const ratio = maxStart > 0 ? start / maxStart : 0;
      const thumbY = trackY + ratio * travel;
      rec.thumb.attr('x', trackX).attr('y', thumbY).attr('width', SCROLL_TRACK_W).attr('height', thumbH);
      rec.progress
        .attr('x', trackX + SCROLL_TRACK_W + 8)
        .attr('y', thumbY + thumbH / 2)
        .text(`${{start + 1}}-${{Math.min(start + visible, total)}} / ${{total}}`);
      rec.geom = {{ trackY, trackH, thumbH, maxStart, parent }};
    }}
    dragTo(event, rec) {{
      this.setFromPointer(event, rec);
    }}
    jumpTo(event, rec) {{
      this.setFromPointer(event, rec);
    }}
    setFromPointer(event, rec) {{
      if (!rec?.geom) return;
      const {{ trackY, trackH, thumbH, maxStart, parent }} = rec.geom;
      const pointerY = d3.pointer(event, svg.node())[1] - TOP_MARGIN;
      const minY = trackY;
      const maxY = trackY + trackH - thumbH;
      const clampedY = Math.min(Math.max(pointerY - thumbH / 2, minY), maxY);
      const ratio = (clampedY - trackY) / Math.max(1, trackH - thumbH);
      setScrollIndex(parent, Math.round(ratio * maxStart));
    }}
  }}

  const scrollbars = new ScrollbarManager(scrollbarsLayer);

  function hasOpenDescendant(node) {{
    const stack = [...(node.children || [])];
    while (stack.length) {{
      const n = stack.pop();
      if (n.children && n.children.length) return true;
      stack.push(...(n.children || []));
    }}
    return false;
  }}

  function refreshAncestorScrollbarSuppression(fromNode) {{
    let p = fromNode ? fromNode.parent : null;
    while (p) {{
      p._suppressScrollbar = hasOpenDescendant(p);
      p = p.parent;
    }}
  }}

  function update(source, opts = {{ mode: 'toggle' }}) {{
    const isScroll = opts.mode === 'scroll';
    const effectiveHeight = heightFreeze != null ? heightFreeze : currHeight;
    treeLayout.size([effectiveHeight - 200, width - LEFT_MARGIN - 50]);
    let layout = treeLayout(root);
    let nodes = layout.descendants();

    let yDepth = computeDepthX(nodes);
    nodes.forEach(d => {{ d.y = yDepth[d.depth]; }});
    computeDisplayShifts(nodes);

    if (resizeSvgToContent(nodes)) {{
      treeLayout.size([currHeight - 200, width - LEFT_MARGIN - 50]);
      layout = treeLayout(root);
      nodes = layout.descendants();
      yDepth = computeDepthX(nodes);
      nodes.forEach(d => {{ d.y = yDepth[d.depth]; }});
      computeDisplayShifts(nodes);
    }}

    const nodeSel = g.selectAll('g.node').data(nodes, d => d.id || (d.id = ++nextNodeId));
    const nodeEnter = nodeSel.enter().append('g')
      .attr('class', 'node')
      .attr('transform', d => isScroll
        ? `translate(${{d.y}},${{d.displayX}})`
        : `translate(${{source.y0 ?? 0}},${{source.x0 ?? (currHeight / 2 - 100)}})`)
      .style('opacity', isScroll ? 0 : 1)
      .on('click', (event, d) => {{
        hideTooltip();
        const expanding = !d.children;
        if (!expanding) {{
          collapse(d);
          scrollbars.removeDescendantsOf(d);
          scrollbars.remove(d);
          refreshAncestorScrollbarSuppression(d);
        }} else {{
          if (!d._allChildren && d._children) d._allChildren = d._children.slice();
          setVisibleChildren(d);
          if (d.parent) d.parent._suppressScrollbar = true;
        }}
        update(d, {{ mode: 'toggle' }});
      }})
      .on('wheel', (event, d) => {{
        hideTooltip();
        wheelScrollHandler(event, d);
      }});

    nodeEnter.append('rect')
      .attr('class', 'cell-bg')
      .attr('x', d => -nodeWidth(d) / 2)
      .attr('y', d => -nodeHeight(d) / 2)
      .attr('width', d => nodeWidth(d))
      .attr('height', d => nodeHeight(d))
      .attr('rx', 8)
      .attr('ry', 8);

    nodeEnter.append('image')
      .attr('href', d => d.data.image || '')
      .attr('xlink:href', d => d.data.image || '')
      .attr('x', d => -nodeWidth(d) / 2)
      .attr('y', d => -nodeHeight(d) / 2)
      .attr('width', d => nodeWidth(d))
      .attr('height', d => nodeHeight(d))
      .on('mouseenter', (event, d) => showTooltip(displayLabel(d), event))
      .on('mousemove', event => moveTooltip(event))
      .on('mouseleave', hideTooltip);

    nodeEnter.append('rect')
      .attr('class', 'cell-frame')
      .attr('x', d => -nodeWidth(d) / 2)
      .attr('y', d => -nodeHeight(d) / 2)
      .attr('width', d => nodeWidth(d))
      .attr('height', d => nodeHeight(d))
      .attr('rx', 8)
      .attr('ry', 8);

    const badgeEnter = nodeEnter.append('g').attr('class', 'ligand-badge');
    badgeEnter.append('rect');
    badgeEnter.append('text');

    const nodeUpdate = nodeEnter.merge(nodeSel);
    nodeUpdate.select('.cell-bg')
      .attr('x', d => -nodeWidth(d) / 2)
      .attr('y', d => -nodeHeight(d) / 2)
      .attr('width', d => nodeWidth(d))
      .attr('height', d => nodeHeight(d));

    nodeUpdate.select('.cell-frame')
      .attr('x', d => -nodeWidth(d) / 2)
      .attr('y', d => -nodeHeight(d) / 2)
      .attr('width', d => nodeWidth(d))
      .attr('height', d => nodeHeight(d));

    nodeUpdate.select('image')
      .attr('href', d => d.data.image || '')
      .attr('xlink:href', d => d.data.image || '')
      .attr('x', d => -nodeWidth(d) / 2)
      .attr('y', d => -nodeHeight(d) / 2)
      .attr('width', d => nodeWidth(d))
      .attr('height', d => nodeHeight(d));

    nodeUpdate.each(function(d) {{
      const badge = d3.select(this).select('.ligand-badge');
      layoutLigandBadge(badge, d);
      const canOpen = ligandCountUnder(d) > 0;
      badge
        .classed('clickable', canOpen)
        .classed('disabled', !canOpen)
        .attr('role', canOpen ? 'button' : null)
        .attr('tabindex', canOpen ? 0 : null)
        .attr('aria-label', canOpen ? `Open ligand list (${{ligandCountUnder(d)}})` : null)
        .on('click', canOpen ? event => {{
          event.stopPropagation();
          renderLigandListFor(d);
        }} : null)
        .on('keydown', canOpen ? event => {{
          if (event.key === 'Enter' || event.key === ' ') {{
            event.preventDefault();
            event.stopPropagation();
            renderLigandListFor(d);
          }}
        }} : null);
    }});

    nodeUpdate.transition().duration(isScroll ? 200 : 300)
      .style('opacity', 1)
      .attr('transform', d => `translate(${{d.y}},${{d.displayX}})`);

    nodeSel.exit().transition().duration(isScroll ? 200 : 300)
      .style('opacity', 0)
      .remove();

    const linkSel = g.selectAll('path.link').data(layout.links(), d => d.target.id);
    const linkEnter = linkSel.enter().insert('path', 'g')
      .attr('class', 'link')
      .attr('d', d => {{
        if (isScroll) return diagonal({{ source: {{ x: d.source.displayX, y: d.source.y }}, target: {{ x: d.target.displayX, y: d.target.y }} }});
        const origin = {{ x: source.displayX ?? source.x0 ?? (currHeight / 2 - 100), y: source.y0 ?? 0 }};
        return diagonal({{ source: origin, target: origin }});
      }})
      .style('opacity', isScroll ? 0 : 1);

    linkEnter.merge(linkSel).transition().duration(isScroll ? 200 : 300)
      .style('opacity', 1)
      .attr('d', d => diagonal({{ source: {{ x: d.source.displayX, y: d.source.y }}, target: {{ x: d.target.displayX, y: d.target.y }} }}));

    linkSel.exit().transition().duration(isScroll ? 200 : 300)
      .style('opacity', 0)
      .remove();

    nodes.forEach(d => {{
      d.x0 = d.displayX;
      d.y0 = d.y;
    }});
    scrollbars.updateAll(nodes);
    heightFreeze = null;
  }}

  function wheelScrollHandler(event, d) {{
    let target = d ? d.parent : null;
    while (target && !isScrollable(target)) target = target.parent;
    if (!target) return;
    event.preventDefault();
    event.stopPropagation();
    const dir = Math.sign(event.deltaY);
    if (dir === 0) return;
    scrollColumn(target, dir, event.shiftKey ? MAX_VISIBLE : 1);
  }}

  function setScrollIndex(parent, newIndex) {{
    ensureAllChildren(parent);
    const maxStart = Math.max(0, parent._allChildren.length - MAX_VISIBLE);
    const clamped = Math.min(Math.max(0, newIndex), maxStart);
    if (clamped === (parent.childIndex || 0)) return;
    parent.childIndex = clamped;
    setVisibleChildren(parent);
    collapseChildrenNotInVisibleWindow(parent);
    update(parent, {{ mode: 'scroll' }});
  }}

  function scrollColumn(parent, dir, step) {{
    ensureAllChildren(parent);
    setScrollIndex(parent, (parent.childIndex || 0) + dir * step);
  }}

  function layoutLigandBadge(badge, d) {{
    const count = ligandCountUnder(d);
    const padX = 12;
    const padY = 4;
    const text = badge.select('text')
      .text(`${{count}} ligand${{count === 1 ? '' : 's'}}`)
      .attr('text-anchor', 'middle')
      .attr('dominant-baseline', 'middle')
      .attr('x', 0)
      .attr('y', 0);
    const tb = text.node().getBBox();
    const w = Math.ceil(tb.width + padX * 2);
    const h = Math.ceil(tb.height + padY * 2 - 4);
    badge.select('rect').attr('width', w).attr('height', h).attr('rx', h / 2).attr('ry', h / 2);
    const x = nodeWidth(d) / 2 + h / 2 - w;
    const y = -nodeHeight(d) / 2 - h / 2;
    badge.attr('transform', `translate(${{x}},${{y}})`);
    text.attr('x', w / 2).attr('y', h / 2 + 1);
  }}

  function diagonal(d) {{
    return `M${{d.source.y}},${{d.source.x}}
            C${{(d.source.y + d.target.y) / 2}},${{d.source.x}}
             ${{(d.source.y + d.target.y) / 2}},${{d.target.x}}
             ${{d.target.y}},${{d.target.x}}`;
  }}

  function collapseChildrenNotInVisibleWindow(parent) {{
    const visibleSet = new Set((parent.children || []).map(k => k));
    const kids = parent._allChildren || parent.children || parent._children || [];
    for (const k of kids) {{
      if (!visibleSet.has(k)) {{
        collapse(k);
        scrollbars.removeDescendantsOf(k);
        scrollbars.remove(k);
      }}
    }}
  }}

  function escapeHtml(str) {{
    return String(str).replace(/[&<>"']/g, s => ({{ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }}[s]));
  }}

  function collectLigandsUnder(anchor) {{
    const out = new Map();
    const stack = [anchor];
    while (stack.length) {{
      const n = stack.pop();
      if (isLigandNode(n)) {{
        const id = n.data.ligand_id || n.data.name;
        if (!out.has(id)) out.set(id, {{
          id,
          label: n.data.label || id,
          smiles: n.data.smiles || '',
          image: n.data.image || ''
        }});
        continue;
      }}
      for (const kid of allKids(n)) stack.push(kid);
    }}
    return Array.from(out.values()).sort((a, b) => String(a.id).localeCompare(String(b.id), undefined, {{ numeric: true }}));
  }}

  function renderLigandListFor(anchor) {{
    const ligands = collectLigandsUnder(anchor);
    const count = ligands.length;
    const title = `${{count}} ligand${{count === 1 ? '' : 's'}} of ${{displayLabel(anchor)}}`;
    if (!count) {{
      openModal(title, '<p>No ligands found in this branch.</p>');
      return;
    }}
    const rows = ligands.map((lig, i) => `
      <tr>
        <td class="no">${{i + 1}}</td>
        <td class="id">${{escapeHtml(lig.label)}}</td>
        <td class="img"><img src="${{lig.image}}" alt="ligand ${{escapeHtml(lig.label)}}" data-ligand-id="${{escapeHtml(lig.id)}}" tabindex="0"></td>
      </tr>`).join('');
    openModal(title, `
      <table class="ligands-table" role="table" aria-label="Ligands">
        <thead><tr><th class="no">No.</th><th class="id">ID</th><th class="img">Image</th></tr></thead>
        <tbody>${{rows}}</tbody>
      </table>`);
  }}

  function ligandCountUnder(d) {{
    if (d._ligandCount == null) d._ligandCount = collectLigandsUnder(d).length;
    return d._ligandCount;
  }}

  if (root.children) root.children.forEach(collapse);
  collapse(root);
  if (OPEN_ROOT) setVisibleChildren(root);
  update(root, {{ mode: 'init' }});
}})();
</script>
</body>
</html>
"""


__all__ = [
    'tree_to_html',
]
