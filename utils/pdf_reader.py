from PyPDF2 import PdfReader

def extract_text_from_pdf(file):

    pdf = PdfReader(file)

    text = ""

    for page in pdf.pages:
        extracted = page.extract_text()

        if extracted:
            text += extracted + " "

    return text