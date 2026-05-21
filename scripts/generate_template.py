"""Génère templates/fiche_client.pdf — un AcroForm standard pour les tests."""
from pathlib import Path

from reportlab.lib.colors import Color, black, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas

OUTPUT = Path(__file__).parents[1] / "templates" / "fiche_client.pdf"

# Champs AcroForm : (nom_champ, label_affiché, x, y, largeur)
FIELDS = [
    # Identité
    ("client_nom",            "Nom",                    3.5, 24.5, 7.0),
    ("client_prenom",         "Prénom",                 3.5, 23.2, 7.0),
    ("client_date_naissance", "Date de naissance",      3.5, 21.9, 5.0),
    ("client_lieu_naissance", "Lieu de naissance",      3.5, 20.6, 7.0),
    ("client_nationalite",    "Nationalité",            3.5, 19.3, 5.0),
    ("client_nom_complet",    "Nom complet (titulaire)",3.5, 18.0, 7.0),
    # CNI
    ("cni_numero",            "N° CNI",                 3.5, 16.2, 6.0),
    ("cni_date_expiration",   "Date expiration CNI",    3.5, 14.9, 5.0),
    # Adresse
    ("client_adresse",        "Adresse",                3.5, 13.1, 12.0),
    ("client_cp",             "Code postal",            3.5, 11.8, 3.0),
    ("client_ville",          "Ville",                  7.5, 11.8, 7.5),
    # RIB
    ("rib_iban",              "IBAN",                   3.5, 10.0, 12.0),
    ("rib_bic",               "BIC",                    3.5,  8.7, 4.0),
    ("rib_banque",            "Banque",                 3.5,  7.4, 7.0),
    ("rib_domiciliation",     "Domiciliation",          3.5,  6.1, 7.0),
    # Justificatif
    ("justif_date",           "Date justificatif",      3.5,  4.3, 5.0),
    ("justif_fournisseur",    "Fournisseur",            3.5,  3.0, 7.0),
]

FIELD_HEIGHT = 0.7 * cm


def generate() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(OUTPUT), pagesize=A4)
    w, h = A4

    # En-tête
    c.setFont("Helvetica-Bold", 16)
    c.drawString(2 * cm, h - 2 * cm, "SMA BTP — Fiche Client")
    c.setFont("Helvetica", 9)
    c.drawString(2 * cm, h - 2.6 * cm, "Document de collecte — usage interne")

    c.setFont("Helvetica-Bold", 11)
    sections = {
        24.5: "IDENTITÉ",
        16.2: "CARTE NATIONALE D'IDENTITÉ",
        13.1: "ADRESSE",
        10.0: "COORDONNÉES BANCAIRES (RIB)",
        4.3:  "JUSTIFICATIF DE DOMICILE",
    }
    for y_cm, label in sections.items():
        c.setFillColorRGB(0.2, 0.2, 0.6)
        c.rect(2 * cm, (y_cm + 0.9) * cm, w - 4 * cm, 0.6 * cm, fill=1, stroke=0)
        c.setFillColorRGB(1, 1, 1)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(2.3 * cm, (y_cm + 1.05) * cm, label)
        c.setFillColorRGB(0, 0, 0)

    c.setFont("Helvetica", 9)
    for field_name, label, x_cm, y_cm, width_cm in FIELDS:
        x, y = x_cm * cm, y_cm * cm
        field_w = width_cm * cm

        # Label
        c.setFont("Helvetica", 8)
        c.setFillColorRGB(0.3, 0.3, 0.3)
        c.drawString(x, y + FIELD_HEIGHT + 1, label)
        c.setFillColorRGB(0, 0, 0)

        # Champ AcroForm texte
        c.acroForm.textfield(
            name=field_name,
            tooltip=label,
            x=x,
            y=y,
            width=field_w,
            height=FIELD_HEIGHT,
            fontSize=9,
            borderColor=Color(0.6, 0.6, 0.6),
            fillColor=Color(0.97, 0.97, 1),
            textColor=black,
            forceBorder=True,
        )

    # Signature
    c.setFont("Helvetica", 8)
    c.setFillColorRGB(0.5, 0.5, 0.5)
    c.drawString(2 * cm, 1.2 * cm, "Généré automatiquement — SMA BTP — Usage interne RGPD")

    c.save()
    print(f"✓ Template généré : {OUTPUT}")


if __name__ == "__main__":
    generate()
