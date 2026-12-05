"""Read publicly accessible listing pages without using a CAPTCHA service."""

from urllib.parse import urljoin

from bs4 import BeautifulSoup
from requests import Session


def read_page(session: Session, url: str) -> BeautifulSoup:
    response = session.get(url, timeout=30)
    response.raise_for_status()
    page = BeautifulSoup(response.content, "html.parser")
    if page.select_one('[name="g-recaptcha-response"], .g-recaptcha'):
        raise RuntimeError("The site requires verification. Use the bundled data to run the experiments.")
    return page


def listing_urls(session: Session, url: str) -> list[str]:
    page = read_page(session, url)
    return [urljoin(url, link["href"]) for link in page.select(".content-item a[href]")]


def extract_property_info(session: Session, url: str) -> dict[str, str]:
    page = read_page(session, url)
    fields = {}
    for row in page.select(".moreinfor1 tr"):
        cells = row.find_all("td")
        for key, value in zip(cells[::2], cells[1::2]):
            fields[key.get_text(strip=True)] = value.get_text(strip=True)

    for label, selector in {
        "Giá": ".price .value",
        "Diện tích": ".square .value",
        "Địa chỉ": ".address .value",
    }.items():
        element = page.select_one(selector)
        if element is not None:
            fields[label] = element.get_text(strip=True)
    return fields
