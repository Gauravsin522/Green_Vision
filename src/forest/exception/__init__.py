import os
import sys
import traceback

def error_message_detail(error: Exception, error_detail=sys) -> str:
    """
    Extracts detailed error information including filename and line number.

    Parameters:
    - error (Exception): The original exception object.
    - error_detail (module): Typically the sys module to access exc_info.

    Returns:
    - str: Formatted error message with file name and line number.
    """
    try:
        _, _, exc_tb = error_detail.exc_info()

        if exc_tb is None:
            return f"Error occurred: {str(error)}"

        file_name = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
        line_number = exc_tb.tb_lineno
        error_message = (
            f"Error occurred in python script [{file_name}] "
            f"at line [{line_number}]: {str(error)}"
        )

        return error_message

    except Exception as e:
        return (
            f"Error occurred: {str(error)}. "
            f"Additionally, error in exception handling: {str(e)}"
        )
class ForestException(Exception):
    """
    Custom exception class for structured error reporting in projects.
    """

    def __init__(self, error: Exception, error_detail=sys):
        """
        Initializes the ForestException with detailed error context.

        Parameters:
        - error (Exception): The original exception.
        - error_detail (module): Typically the sys module to access exc_info.
        """
        super().__init__(str(error))
        self.error_message = error_message_detail(error, error_detail)

    def __str__(self) -> str:
        """
        Returns the detailed error message when the exception is printed.

        Returns:
        - str: Detailed error message.
        """
        return self.error_message
