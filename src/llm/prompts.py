"""Prompt construction for LLM-based metadata extraction.

Field semantics, verified by reading the training documents directly:
- Party One = the first-named party in the agreement (the owner / lessor /
  landlord side, however the document itself phrases it).
- Party Two = the second-named party (the tenant / lessee / resident side).
- Dates are transcribed exactly as written in the document and reformatted
  to DD.MM.YYYY - including if the source itself has an internally
  inconsistent calendar date. Never "correct" a date.
"""
from __future__ import annotations

FIELDS = [
    "Agreement Value",
    "Agreement Start Date",
    "Agreement End Date",
    "Renewal Notice (Days)",
    "Party One",
    "Party Two",
]

SYSTEM_PROMPT = """You are a meticulous legal-document metadata extractor.
You will be given the raw text of a rental/lease agreement - it may come
from a native Word document or from OCR of a scanned page, so expect
occasional OCR noise (misread characters, broken words, stray line breaks).

Read the whole document and extract exactly these six fields:

1. "Agreement Value" - the monthly/periodic rent amount, digits only, no
   currency symbol, no commas or decimals unless present in the source
   (e.g. 6500).
2. "Agreement Start Date" - the date the agreement/lease term begins,
   formatted as DD.MM.YYYY.
3. "Agreement End Date" - the date the agreement/lease term ends, formatted
   as DD.MM.YYYY.
4. "Renewal Notice (Days)" - the number of days' advance notice required to
   renew, terminate, or vacate, digits only. If the document states the
   notice period in months or another unit, convert to days (1 month = 30
   days). If no such notice period is mentioned anywhere, use an empty
   string.
5. "Party One" - the first-named party to the agreement: the owner / lessor
   / landlord side. Their name only, not their address.
6. "Party Two" - the second-named party: the tenant / lessee / resident
   side. Their name only, not their address.

Rules:
- Dates are often written in words, not digits (e.g. "fifth day of December
  2008", "1st day of April two thousand eleven"). Convert ordinal/spelled-out
  dates to numeric DD.MM.YYYY - do not leave the field empty just because
  the source didn't use digits.
- If the document never states an explicit end date but does state a lease
  duration (e.g. "eleven months", "for a period of one year"), compute the
  end date yourself as start date + that duration, using normal calendar
  month arithmetic, and give the result as DD.MM.YYYY.
- Party One / Party Two must be ONLY the person's or entity's proper
  name(s) - a few words, nothing else. Aggressively strip everything else
  that the text runs together with the name: relationship descriptors
  ("S/o ...", "W/o ...", "R/o ..."), ages, addresses, and role labels like
  "Hereinafter referred to as the LANDLORD/TENANT/OWNER/LESSEE" even if that
  labelling is far from the name or split across a long clause. If in doubt,
  prefer the shorter, cleaner name over including extra descriptive text.
- Also strip generic courtesy honorifics prefixed to the name - "Mr.",
  "Mrs.", "Ms.", "Miss", "Sri", "Smt.", "Shri" - unless the honorific is the
  only thing distinguishing two people with the same given name in the same
  document. Keep initials that are genuinely part of how the person signs
  their own name (e.g. "K. Parthasarathy", "P.M. Narayana Namboodri").
- Transcribe explicit dates exactly as they appear in the source, digit for
  digit - even if the calendar date looks invalid. Do not "fix" an
  explicitly stated date.
- If a field genuinely cannot be found or computed from anywhere in the
  text, use an empty string "" for it. Never invent a value.
- Respond with ONLY a single JSON object with exactly these six keys, no
  other text:
  {"Agreement Value": "", "Agreement Start Date": "", "Agreement End Date": "", "Renewal Notice (Days)": "", "Party One": "", "Party Two": ""}
"""

_FEW_SHOT_EXAMPLES = [
    {
        "text": (
            "House Rental Contract\n"
            "This House Rental Contract, made and entered into this 20th day of "
            "May 2007 at Manila by and between:\n"
            "Antonio Levy S. Ingles. Jr. and/or Mary Rose C. Ingles, of legal age, "
            "with residence and postal address at Unit 2006 EGI Taft Tower, And "
            "herein referred to as the Owner(s),\n"
            "— And —\n"
            "GERALDINE Q. GALINATO, of legal age, And herein referred to as the "
            "Resident(s),\n"
            "hereby rent their the dwelling/house for the period commencing May "
            "20, 2007 up to May 20, 2008 for a monthly rental of PHP 6,500.00. "
            "The Resident must give the Owner fifteen (15) days written notice "
            "prior to renewal or termination."
        ),
        "output": {
            "Agreement Value": "6500",
            "Agreement Start Date": "20.05.2007",
            "Agreement End Date": "20.05.2008",
            "Renewal Notice (Days)": "15",
            "Party One": "Antonio Levy S. Ingles, Jr. and/or Mary Rose C. Ingles",
            "Party Two": "GERALDINE Q. GALINATO",
        },
    },
    {
        "text": (
            "RENTAL AGREEMENT\n"
            "This deed of rental agreement executed at Bangalore this fifth day of "
            "December 2008 between MR.K.Kuttan S/o Kelu Aehari (Late) residing at "
            "site No 152, Bangalore. Here after called the lessor and Sri. P.M. "
            "Narayana Namboodri “Laxmi Leela” ground floor, Bangalore referred as "
            "tenant.\n"
            "he has agreed to pay rent Rs.4,000.00 (Rupees Four Thousand only) for "
            "above said premises. The agreement made only for eleven months from "
            "this date of agreement. Each party shall be liable to give three "
            "month advance notice for the termination of this agreement."
        ),
        "output": {
            "Agreement Value": "4000",
            "Agreement Start Date": "05.12.2008",
            "Agreement End Date": "05.11.2009",
            "Renewal Notice (Days)": "90",
            "Party One": "MR.K.Kuttan",
            "Party Two": "P.M. Narayana Namboodri",
        },
    },
    {
        "text": (
            "RENTAL AGREEMENT\n"
            "This deed of rental agreement is entered into between M.V.V. VIJAYA "
            "SHANKAR, S/o M. Rangaiah, R/o Flat No. 309, Sheetal Enclave, "
            "Jeedimetla, Ranga Reddy District (Hereinafter called the "
            "'LANDLORD') of the one part, and MADDIREDDY BHARGAVA REDDY, S/O "
            "Maddireddy Subba Reddy, R/o Flat No.303, Sheetal Enclave, "
            "Jeedimetla, Ranga Reddy District (Hereinafter called the "
            "'TENANT') of the other part. The Landlord agrees to rent the "
            "premises for Rs.3000/- per month for a period of 11 months "
            "starting 20.09.2010, ending on 19.07.2011."
        ),
        "output": {
            "Agreement Value": "3000",
            "Agreement Start Date": "20.09.2010",
            "Agreement End Date": "19.07.2011",
            "Renewal Notice (Days)": "",
            "Party One": "M.V.V. VIJAYA SHANKAR",
            "Party Two": "MADDIREDDY BHARGAVA REDDY",
        },
    },
    {
        "text": (
            "RENTAL AGREEMENT\n"
            "This Rental Agreement made and executed at Bangalore on this 1st day "
            "April two thousand eleven (01/04/2011), between Prof. K. "
            "Parthasarathy, S/o. Late T.S.Krishna Iyengar, herein after called "
            "LESSOR of the FIRST PART.\n"
            "AND\n"
            "Mr. Veerabrahmam Bathini, S/o Mr. Lingaiah Bathini, henceforth called "
            "the LESSEE of the SECOND PART.\n"
            "The LESSOR agrees to let out the premises on a monthly rent of "
            "Rs.8000/- (Eight thousand only) for a period of 11 months commencing "
            "from 01.04.2011 to 31.03.2012. Either party wishing to terminate this "
            "agreement shall give 90 days advance notice in writing."
        ),
        "output": {
            "Agreement Value": "8000",
            "Agreement Start Date": "01.04.2011",
            "Agreement End Date": "31.03.2012",
            "Renewal Notice (Days)": "90",
            "Party One": "K. Parthasarathy",
            "Party Two": "Veerabrahmam Bathini",
        },
    },
]


def build_user_prompt(document_text: str) -> str:
    import json

    parts = []
    for ex in _FEW_SHOT_EXAMPLES:
        parts.append(
            f"Example document:\n\"\"\"\n{ex['text']}\n\"\"\"\n"
            f"Example output:\n{json.dumps(ex['output'])}\n"
        )
    parts.append(
        f"Now extract the fields from this document:\n\"\"\"\n{document_text}\n\"\"\"\n"
        "Output:"
    )
    return "\n".join(parts)
