"""
WSGI config for citra_vgg16_django project.
"""

import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'citra_vgg16_django.settings')

application = get_wsgi_application()