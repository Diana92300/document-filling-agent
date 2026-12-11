class DocumentFillerError(Exception):
    pass


class InputDataError(DocumentFillerError):
    pass


class DocumentParsingError(DocumentFillerError):
    pass


class MappingValidationError(DocumentFillerError):
    pass


class TransformationError(DocumentFillerError):
    pass


class DocumentFillingError(DocumentFillerError):
    pass


class DocumentValidationError(DocumentFillerError):
    pass


class DatabaseError(DocumentFillerError):
    pass
