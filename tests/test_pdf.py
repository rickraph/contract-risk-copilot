from copilot.pdf import _document, clean_pages

WIDE = "x" * 95   # sets the page's typical line width

# Two pages the way a browser's "Save as PDF" prints them: one line per printed line,
# with the date, the URL, "n/2" and a running header on every page.
PAGE1 = f"""12/21/26, 3:17 PM
Document
Execution Version
{WIDE}
3.
Consideration
3.1
Milestone Payment. In partial consideration of the rights granted by Licensor to Licensee hereunder
as set out in Section 2, Licensee shall pay Licensor a one-time, non-
2
https://www.sec.gov/Archives/edgar/data/1/2/ex101.htm
1/2
"""
PAGE2 = """12/21/26, 3:17 PM
Document
Execution Version
refundable milestone payment of [***].
3.2
Royalty Roll-Up.
https://www.sec.gov/Archives/edgar/data/1/2/ex101.htm
2/2
"""
PAGE3 = """12/21/26, 3:17 PM
Document
Execution Version
(a)
Licensee shall pay royalties.
https://www.sec.gov/Archives/edgar/data/1/2/ex101.htm
3/2
"""


def test_headers_and_footers_are_removed():
    text = "\n".join(clean_pages([PAGE1, PAGE2, PAGE3]))
    for noise in ["3:17 PM", "Document", "Execution Version", "https://", "1/2", "2/2"]:
        assert noise not in text


def test_wrapped_lines_join_across_lines_and_pages():
    pages = clean_pages([PAGE1, PAGE2, PAGE3])
    assert ("In partial consideration of the rights granted by Licensor to Licensee hereunder "
            "as set out in Section 2, Licensee shall pay Licensor a one-time, "
            "non-refundable milestone payment of [***].") in pages[0]
    assert pages[1].startswith("3.2\nRoyalty Roll-Up.")


def test_headings_and_numbered_items_stay_on_their_own_lines():
    pages = clean_pages([PAGE1, PAGE2, PAGE3])
    assert "\n3.\nConsideration\n3.1\nMilestone Payment." in pages[0]
    assert pages[2] == "(a)\nLicensee shall pay royalties."


def test_page_numbers_still_point_at_the_right_page():
    doc = _document(clean_pages([PAGE1, PAGE2, PAGE3]), "x.pdf")
    assert doc.page_of(doc.text.find("Milestone Payment")) == 1
    assert doc.page_of(doc.text.find("Royalty Roll-Up")) == 2
    assert doc.page_of(doc.text.find("Licensee shall pay royalties")) == 3
