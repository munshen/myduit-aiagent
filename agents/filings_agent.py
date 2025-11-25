# agents/filings_agent.py

import requests
import pdfplumber
import os

SEC_HEADERS = {
    "User-Agent": "myduit-aiagent (your-email@example.com)"
}

class FilingsAgent:
    def _get_cik(self, ticker: str):
        """
        Convert ticker -> CIK using SEC API
        """
        try:
            # Try the new API first
            url = "https://www.sec.gov/files/company_tickers.json"
            response = requests.get(url, headers=SEC_HEADERS)
            data = response.json()
            
            # The new format is a dictionary with CIK as keys
            for cik, company_info in data.items():
                if company_info.get("ticker") and company_info["ticker"].upper() == ticker.upper():
                    return str(company_info["cik_str"]).zfill(10)
                    
            # Fallback to old method
            url_old = "https://www.sec.gov/files/company_tickers_exchange.json" 
            response = requests.get(url_old, headers=SEC_HEADERS)
            if response.status_code == 200:
                data = response.json()
                for item in data:
                    if len(item) >= 4 and item[1] and item[1].upper() == ticker.upper():
                        return str(item[3]).zfill(10)
                        
            return None
        except Exception as e:
            print(f"[FilingsAgent] CIK lookup error: {e}")
            return None


    def fetch(self, ticker: str, filing_type="10-K"):
        print(f"[FilingsAgent] Fetching {filing_type} filings for {ticker}...")

        cik = self._get_cik(ticker)
        if cik is None:
            print("[FilingsAgent] CIK not found.")
            return []

        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        filings_data = requests.get(url, headers=SEC_HEADERS).json()

        results = []

        # Loop over recent filings
        forms = filings_data["filings"]["recent"]["form"]
        accession_numbers = filings_data["filings"]["recent"]["accessionNumber"]
        report_dates = filings_data["filings"]["recent"]["reportDate"]

        for i, form in enumerate(forms):
            if form != filing_type:
                continue

            accession = accession_numbers[i].replace("-", "")
            report_date = report_dates[i]

            # Construct PDF URLs
            pdf_url_primary = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{filing_type}.pdf"
            pdf_url_alt = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{accession}.pdf"

            pdf_url = pdf_url_primary if self._url_exists(pdf_url_primary) else pdf_url_alt

            if not self._url_exists(pdf_url):
                continue

            # Download PDF temporarily
            pdf_path = f"temp_{ticker}_{filing_type}_{i}.pdf"
            with open(pdf_path, "wb") as f:
                f.write(requests.get(pdf_url, headers=SEC_HEADERS).content)

            # Extract text
            text = self._extract_pdf(pdf_path)

            # Remove temp PDF
            os.remove(pdf_path)

            results.append({
                "ticker": ticker,
                "type": filing_type,
                "date": report_date,
                "text": text
            })

        return results

    def _extract_pdf(self, pdf_path):
        try:
            with pdfplumber.open(pdf_path) as pdf:
                return "\n".join(page.extract_text() or "" for page in pdf.pages)
        except Exception as e:
            print(f"[FilingsAgent] PDF extraction failed: {e}")
            return ""

    def _url_exists(self, url):
        try:
            resp = requests.head(url, headers=SEC_HEADERS, allow_redirects=True)
            return resp.status_code == 200
        except:
            return False
