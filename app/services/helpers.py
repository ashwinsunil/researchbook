from jinja2 import Template
from app.core.config import APP_PATH
import logging
logger = logging.getLogger(__name__)


def get_prompt_template(template_name: str, **kwargs):
    try:
        template_path = APP_PATH / "prompts" / f"{template_name}.txt"
        with open(template_path, "r") as temp:
            template = Template(temp.read())
        return template.render(**kwargs)
    except Exception as e:
        logger.exception(e)
        raise
