# pages包初始化文件
from .prediction import prediction_page
from .login import login_register_page, logout
from .data_overview import data_overview_page
from .shot_position import shot_position_page
from .shot_type import shot_type_page
from .accuracy_analysis import accuracy_analysis_page

__all__ = [
    'prediction_page',
    'login_register_page',
    'logout',
    'data_overview_page',
    'shot_position_page',
    'shot_type_page',
    'accuracy_analysis_page'
] 