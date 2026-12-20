from django.urls import include, path


urlpatterns = [path("", include("captioner.urls"))]
