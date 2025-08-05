"""
ForestException Module

This module provides a custom exception class `ForestException` and a utility 
function `error_message_detail()` for structured and enriched error reporting.
"""

import os
import sys
import traceback

def error_message_detail(error: Exception, error_detail=sys) -> str:
    """
    Extracts detailed traceback information such as file name, line number,
    and the original error message.

    Parameters:
    - error (Exception): The caught exception instance.
    - error_detail (module): The module containing `exc_info()` (usually `sys`).

    Returns:
    - str: Formatted error message with traceback context.
    """
    try:
        # Unpack exception information (type, value, traceback object)
        _, _, exc_tb = error_detail.exc_info()

        # 🧯 In case no traceback is available (edge case)
        if exc_tb is None:
            return f"🚨 Error occurred: {str(error)}"

        # 🎯 Extract file name and line number from traceback
        file_name = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
        line_number = exc_tb.tb_lineno

        # 📝 Construct detailed error message
        error_message = (
            f"🚨 Error in script: [{file_name}] "
            f"at line [{line_number}] 🔍 {str(error)}"
        )
        return error_message

    except Exception as e:
        # ⚠️ If error occurs while handling the error itself
        return (
            f"🚨 Original Error: {str(error)}. "
            f"⚠️ Additionally, failed to process traceback: {str(e)}"
        )


class ForestException(Exception):
    """
    Custom exception for logging or raising structured error messages
    with filename and line number context.
    """

    def __init__(self, error: Exception, error_detail=sys):
        """
        Initialize the custom exception and extract error message details.

        Parameters:
        - error (Exception): The original error/exception.
        - error_detail (module): Typically `sys` for traceback access.
        """
        super().__init__(str(error))
        self.error_message = error_message_detail(error, error_detail)

    def __str__(self) -> str:
        """
        Override string representation to return the detailed error message.

        Returns:
        - str: The enhanced error message with context.
        """
        return self.error_message
