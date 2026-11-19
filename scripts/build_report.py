"""Convert the research report to offline HTML and optionally a checked PDF."""

import argparse
from pathlib import Path

import markdown


ROOT = Path(__file__).resolve().parents[1]


def main():
    """Render Markdown without changing its scientific claims or numbers."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, help="Optional PDF destination; requires Chromium and Playwright")
    args = parser.parse_args()
    source = ROOT / "doc/REPORT.md"
    content = markdown.markdown(source.read_text(), extensions=["tables", "fenced_code"])
    template = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PPO 具身智能：5090 复现与任务阶梯研究报告</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#e9eded;color:#1b2b38;font:17px/1.8 "Microsoft YaHei","Noto Sans CJK SC",system-ui,sans-serif}
main{max-width:960px;margin:30px auto;padding:45px 60px;background:white}
h1{font-size:32px;line-height:1.4}h2{font-size:24px;margin-top:36px;border-bottom:1px solid #d6e1e3;padding-bottom:8px}h3{font-size:19px;margin-top:24px}
p{margin:12px 0}a{color:#126b77}table{border-collapse:collapse;width:100%;font-size:15px;margin:20px 0}th,td{padding:9px 12px;border:1px solid #d6e1e3;text-align:left}th{background:#edf3f3}
img{display:block;max-width:100%;height:auto;margin:15px auto}pre{white-space:pre-wrap;background:#f2f5f5;padding:18px;font:14px/1.8 "Microsoft YaHei",monospace}code{overflow-wrap:anywhere}
@page{size:A4;margin:18mm 17mm 20mm}
@media print{body{background:white;font-size:10.5pt;line-height:1.65}main{max-width:none;margin:0;padding:0}h1{font-size:22pt}h2{font-size:16pt;margin-top:22px}h3{font-size:12pt}h1,h2,h3{break-after:avoid}table,pre,img{break-inside:avoid}table{font-size:9pt}th,td{padding:6px 8px}pre{font-size:9pt}p{orphans:3;widows:3}a{color:inherit;text-decoration:none}}
@media(max-width:700px){main{padding:24px}table{font-size:12px}}
</style><main>''' + content + '</main></html>'
    output = ROOT / "doc/REPORT.html"
    output.write_text(template)
    print(output)
    if args.pdf:
        from playwright.sync_api import sync_playwright
        from pypdf import PdfReader
        args.pdf.parent.mkdir(parents=True, exist_ok=True)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(output.as_uri())
            page.evaluate("document.fonts.ready")
            assert page.locator("img").evaluate_all("images => images.every(i => i.complete && i.naturalWidth > 0)")
            page.pdf(path=str(args.pdf), print_background=True, prefer_css_page_size=True,
                     display_header_footer=True, header_template="<span></span>",
                     footer_template='<div style="font-size:9px;width:100%;text-align:center;color:#666"><span class="pageNumber"></span> / <span class="totalPages"></span></div>')
            browser.close()
        pdf = PdfReader(args.pdf)
        text = "".join(page.extract_text() for page in pdf.pages)
        assert "学习率" in text and "复现" in text
        assert all(page.extract_text().strip() for page in pdf.pages)
        print(f"PDF: {args.pdf}; {len(pdf.pages)} nonempty pages; Chinese text extracted")


if __name__ == "__main__":
    main()
