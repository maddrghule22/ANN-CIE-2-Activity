from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import os

def create_pdf(output_path):
    c = canvas.Canvas(output_path, pagesize=A4)
    width, height = A4
    margin = 50
    y = height - margin
    line_height = 14
    def draw_text(text, bold=False):
        nonlocal y
        if bold:
            c.setFont('Helvetica-Bold', 12)
        else:
            c.setFont('Helvetica', 12)
        c.drawString(margin, y, text)
        y -= line_height
    # Header
    draw_text('Activity Report', bold=True)
    y -= line_height
    draw_text('Name: Dhruv Gosavi')
    draw_text('Roll No: AD3162')
    draw_text('Division: A')
    from datetime import datetime
    draw_text('Date: ' + datetime.now().strftime('%Y-%m-%d'))
    y -= line_height
    draw_text('---')
    y -= line_height
    draw_text('Insert activity details here.')
    c.showPage()
    c.save()

if __name__ == '__main__':
    output_file = os.path.join(os.path.dirname(__file__), 'activity_report.pdf')
    create_pdf(output_file)
    print('PDF generated at', output_file)
