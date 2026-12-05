
from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.views.static import serve

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', include('classifier.urls')),

    # Temporary media serving for prototype deployment
    path(
        'media/<path:path>',
        serve,
        {'document_root': settings.MEDIA_ROOT},
    ),
]
