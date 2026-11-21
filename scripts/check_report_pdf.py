"""Check PDF text, images and nonblank rendering entirely on the report server."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import unicodedata

from PIL import ImageStat
from pypdf import PdfReader
import pypdfium2 as pdfium


def normalized(text):
    """Apply Unicode NFKC normalization and remove whitespace for PDF text comparisons."""
    return ''.join(unicodedata.normalize('NFKC', text).split())


def main():
    """Check PDF text and nonblank page renders, then save server-local automated verification metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expect-text', action='append', default=[])
    args = parser.parse_args()
    reader = PdfReader(args.pdf)
    texts = [page.extract_text() or '' for page in reader.pages]
    combined = normalized(''.join(texts))
    if not texts or any(not text.strip() for text in texts):
        raise ValueError('Empty PDF or a page without extractable text')
    for token in args.expect_text:
        if normalized(token) not in combined:
            raise ValueError(f'Missing expected report text: {token}')
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    document = pdfium.PdfDocument(args.pdf)
    try:
        for index, text in enumerate(texts):
            page = document[index]
            bitmap = None
            try:
                bitmap = page.render(scale=.35)
                deviation = max(ImageStat.Stat(bitmap.to_pil().convert('RGB')).stddev)
                if deviation <= 5:
                    raise ValueError(f'Blank or near-blank rendering on page {index+1}')
                records.append(dict(page=index+1, text_characters=len(text),
                    image_objects=len(reader.pages[index].images),
                    maximum_channel_stddev=deviation))
            finally:
                if bitmap is not None:
                    bitmap.close()
                page.close()
    finally:
        document.close()
    result = dict(pdf=str(args.pdf), pdf_sha256=hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
        verification_host=socket.gethostname(), page_count=len(records), pages=records,
        expected_text=args.expect_text, passed=True, visual_human_review=False,
        note='Server-local automated content and nonblank-render checks; this is not a human visual layout review.')
    (args.output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({key: result[key] for key in
        ('pdf_sha256','verification_host','page_count','passed','visual_human_review')}))


if __name__ == '__main__':
    main()
