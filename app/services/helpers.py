from jinja2 import Template
from app.core.config import APP_PATH


def get_prompt_template(template_name: str, **kwargs):
    template_path = APP_PATH / "prompts" / f"{template_name}.txt"
    with open(template_path, "r") as temp:
        template = Template(temp.read())
    return template.render(**kwargs)
