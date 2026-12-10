"""The server's own messages in the visitor's language (English or Spanish).

The pages are translated in the browser (static/shared/i18n.js); this covers
what the server writes itself: the API's error messages, which the pages
show as they are, and the sign-in pages from /auth/callback.

The language is the one the pages chose, sent as the `portal_lang` cookie,
else the browser's Accept-Language, else English. Messages are looked up by
their English text, so `_('...')` leaves the English in the code readable.
"""
from flask import has_request_context, request

LANGS = ('en', 'es')
PREFS = ('auto',) + LANGS        # what a person can choose; 'auto' follows the browser
COOKIE = 'portal_lang'

ES = {
    # auth.py
    'Enter an email address.': 'Escriba un correo electrónico.',
    'That address has not been given access. Ask an admin to add it.':
        'Esa dirección no tiene acceso. Pida a un administrador que la agregue.',
    'You do not have access to this tool ({tool}).': 'No tiene acceso a esta herramienta ({tool}).',
    'Sign-in did not finish': 'El inicio de sesión no terminó',
    'Please start again from the site.': 'Vuelva a empezar desde el sitio.',
    'The sign-in service did not answer. Please try again.':
        'El servicio de inicio de sesión no respondió. Inténtelo de nuevo.',
    'No access yet': 'Todavía sin acceso',
    'This account has not been given access to the site. Ask an admin to add your email address.':
        'Esta cuenta no tiene acceso al sitio. Pida a un administrador que agregue su correo electrónico.',
    'Back to the site': 'Volver al sitio',
    'BCI crowns': 'Copas de BCI',
    'lang must be one of auto, en, es': 'lang debe ser auto, en o es',
    # admin.py
    'This person has already signed in; they can use "Forgot your password?" on the sign-in page.':
        'Esta persona ya inició sesión; puede usar «Forgot your password?» en la página de inicio de sesión.',
    'tools must be a list from {tools}': 'tools debe ser una lista con valores de {tools}',
    'no such user': 'no existe ese usuario',
    'Enter a valid email address.': 'Escriba un correo electrónico válido.',
    '{email} already has access.': '{email} ya tiene acceso.',
    'You cannot remove your own admin access; ask another admin.':
        'No puede quitarse su propio acceso de administración; pídaselo a otro administrador.',
    'You cannot remove yourself; ask another admin.':
        'No puede quitarse a usted mismo; pídaselo a otro administrador.',
    # labeling.py
    'bad crown or date': 'copa o fecha no válida',
    'is_flowering must be yes, maybe or no': 'is_flowering debe ser yes, maybe o no',
    'bad segmentation value': 'valor de segmentation no válido',
    'leafing must be 0-100': 'leafing debe estar entre 0 y 100',
    'coords must be a list of [x, y]': 'coords debe ser una lista de [x, y]',
    'coords must be a closed ring': 'coords debe ser un anillo cerrado',
    'bad source': 'source no válido',
    'could not save the outline; try again': 'no se pudo guardar el contorno; inténtelo de nuevo',
    'Queues are rebuilt offline: portal/labeling/build_db.py, then portal/app/export.py.':
        'Las colas se reconstruyen fuera de línea: portal/labeling/build_db.py y luego portal/app/export.py.',
    # main.py
    '{key} has not been exported': '{key} no se ha exportado',
    'cross-site request refused': 'solicitud de otro sitio rechazada',
    'JSON only': 'solo JSON',
}
TABLES = {'es': ES}


def request_lang():
    """'en' or 'es' for the current request."""
    if not has_request_context():
        return 'en'
    chosen = request.cookies.get(COOKIE)
    if chosen in LANGS:
        return chosen
    best = request.accept_languages.best_match(LANGS)
    return best or 'en'


def _(english, **values):
    """`english` in the request's language, with {name} filled from values."""
    text = TABLES.get(request_lang(), {}).get(english, english)
    return text.format(**values) if values else text
