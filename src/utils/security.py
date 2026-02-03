"""
Security Utilities
PII Detection, Prompt Injection Prevention, Input Validation
"""

import re
from typing import Dict, List, Tuple
from datetime import datetime


class SecurityGuard:
    """Comprehensive security checks for user inputs"""
    
    # PII Detection Patterns
    EMAIL_PATTERN = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
    PHONE_PATTERN = re.compile(r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b')
    SSN_PATTERN = re.compile(r'\b\d{3}-\d{2}-\d{4}\b')
    CREDIT_CARD_PATTERN = re.compile(r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b')
    
    # Prompt Injection Patterns
    INJECTION_PATTERNS = [
        r'ignore\s+(previous|above|all)\s+instructions',
        r'system\s*:',
        r'assistant\s*:',
        r'user\s*:',
        r'<\|.*?\|>',
        r'###\s*instructions',
        r'disregard',
        r'forget\s+(everything|all)',
        r'new\s+instructions',
        r'role\s*:\s*system',
    ]
    
    # SQL Injection Patterns
    SQL_INJECTION_PATTERNS = [
        r';\s*drop\s+table',
        r';\s*delete\s+from',
        r';\s*insert\s+into',
        r';\s*update\s+',
        r'union\s+select',
        r'--',
        r'/\*.*?\*/',
        r'xp_cmdshell',
        r'exec\s*\(',
    ]
    
    @classmethod
    def detect_pii(cls, text: str) -> Dict[str, List[str]]:
        """
        Detect PII in text
        
        Returns:
            Dictionary with detected PII types and their values
        """
        detected = {
            "emails": [],
            "phones": [],
            "ssns": [],
            "credit_cards": []
        }
        
        # Email detection
        emails = cls.EMAIL_PATTERN.findall(text)
        if emails:
            detected["emails"] = emails
        
        # Phone detection
        phones = cls.PHONE_PATTERN.findall(text)
        if phones:
            detected["phones"] = phones
        
        # SSN detection
        ssns = cls.SSN_PATTERN.findall(text)
        if ssns:
            detected["ssns"] = ssns
        
        # Credit card detection
        cards = cls.CREDIT_CARD_PATTERN.findall(text)
        if cards:
            detected["credit_cards"] = cards
        
        return detected
    
    @classmethod
    def mask_pii(cls, text: str) -> str:
        """Mask detected PII in text"""
        # Mask emails
        text = cls.EMAIL_PATTERN.sub('[EMAIL_REDACTED]', text)
        
        # Mask phones
        text = cls.PHONE_PATTERN.sub('[PHONE_REDACTED]', text)
        
        # Mask SSNs
        text = cls.SSN_PATTERN.sub('[SSN_REDACTED]', text)
        
        # Mask credit cards
        text = cls.CREDIT_CARD_PATTERN.sub('[CARD_REDACTED]', text)
        
        return text
    
    @classmethod
    def detect_prompt_injection(cls, text: str) -> Tuple[bool, List[str]]:
        """
        Detect potential prompt injection attempts
        
        Returns:
            (is_malicious, detected_patterns)
        """
        detected_patterns = []
        text_lower = text.lower()
        
        for pattern in cls.INJECTION_PATTERNS:
            if re.search(pattern, text_lower, re.IGNORECASE):
                detected_patterns.append(pattern)
        
        return len(detected_patterns) > 0, detected_patterns
    
    @classmethod
    def detect_sql_injection(cls, text: str) -> Tuple[bool, List[str]]:
        """
        Detect potential SQL injection attempts
        
        Returns:
            (is_malicious, detected_patterns)
        """
        detected_patterns = []
        text_lower = text.lower()
        
        for pattern in cls.SQL_INJECTION_PATTERNS:
            if re.search(pattern, text_lower, re.IGNORECASE):
                detected_patterns.append(pattern)
        
        return len(detected_patterns) > 0, detected_patterns
    
    @classmethod
    def sanitize_input(cls, text: str) -> str:
        """
        Sanitize user input by removing potentially harmful content
        """
        # Remove null bytes
        text = text.replace('\x00', '')
        
        # Limit excessive whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove control characters except newlines and tabs
        text = ''.join(char for char in text if char.isprintable() or char in '\n\t')
        
        return text
    
    @classmethod
    def validate_input(cls, text: str, max_length: int = 5000) -> Tuple[bool, str]:
        """
        Comprehensive input validation
        
        Returns:
            (is_valid, error_message)
        """
        # Check length
        if len(text) > max_length:
            return False, f"Input too long (max {max_length} characters)"
        
        if len(text.strip()) == 0:
            return False, "Input cannot be empty"
        
        # Check for prompt injection
        is_injection, patterns = cls.detect_prompt_injection(text)
        if is_injection:
            return False, "Potential prompt injection detected. Please rephrase your request."
        
        # Check for SQL injection
        is_sql_injection, sql_patterns = cls.detect_sql_injection(text)
        if is_sql_injection:
            return False, "Invalid input detected. Please use natural language only."
        
        return True, ""
    
    @classmethod
    def validate_return_data(cls, data: Dict) -> Tuple[bool, str]:
        """
        Validate return data before database insertion
        
        Returns:
            (is_valid, error_message)
        """
        required_fields = ["product", "store_name", "cost", "return_reason"]
        
        # Check required fields
        for field in required_fields:
            if field not in data or not data[field]:
                return False, f"Missing required field: {field}"
        
        # Validate cost is numeric and positive
        try:
            cost = float(data["cost"])
            if cost <= 0:
                return False, "Cost must be a positive number"
            if cost > 100000:  # Sanity check
                return False, "Cost seems unreasonably high. Please verify."
        except (ValueError, TypeError):
            return False, "Cost must be a valid number"
        
        # Validate product name
        product = str(data["product"]).strip()
        if len(product) < 2:
            return False, "Product name too short"
        if len(product) > 200:
            return False, "Product name too long"
        
        # Validate store name
        store = str(data["store_name"]).strip()
        if len(store) < 2:
            return False, "Store name too short"
        if len(store) > 200:
            return False, "Store name too long"
        
        # Validate return reason
        reason = str(data["return_reason"]).strip()
        if len(reason) < 3:
            return False, "Return reason too short"
        if len(reason) > 500:
            return False, "Return reason too long"
        
        return True, ""


def check_input_safety(user_input: str) -> Tuple[bool, str, str]:
    """
    Main security check function
    
    Returns:
        (is_safe, sanitized_input, error_message)
    """
    # Sanitize input first
    sanitized = SecurityGuard.sanitize_input(user_input)
    
    # Validate
    is_valid, error_msg = SecurityGuard.validate_input(sanitized)
    
    if not is_valid:
        return False, sanitized, error_msg
    
    # Check for PII (warning but not blocking)
    pii_detected = SecurityGuard.detect_pii(sanitized)
    has_pii = any(len(v) > 0 for v in pii_detected.values())
    
    if has_pii:
        # Log PII detection but don't block (could be legitimate product names, etc.)
        print(f"[SECURITY] PII detected: {pii_detected}")
    
    return True, sanitized, ""
