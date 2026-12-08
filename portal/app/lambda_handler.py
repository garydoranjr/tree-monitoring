"""Entry point of the hosted API: the Flask app behind a Lambda Function URL."""
from apig_wsgi import make_lambda_handler

from portal.app.main import cloud_app

handler = make_lambda_handler(cloud_app(), binary_support=True)
