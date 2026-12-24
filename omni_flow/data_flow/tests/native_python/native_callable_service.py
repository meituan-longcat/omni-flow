"""CPU business fixture exported through the actual versioned byte service ABI.

No MM or framework lifecycle is emulated. Retain/release owns the ctypes table
until every imported native service reference has physically dropped.
"""
import ctypes as c
import json
import os
from native_service_probe import Bytes, ServiceV2, Submit, Reply
import itertools

_NAME = b'omni.python_rust_bridge.native_service.v2'
_owners = {}
_Life = c.CFUNCTYPE(None,c.c_void_p)
_Destructor = c.CFUNCTYPE(None,c.c_void_p)
_get_pointer = c.PYFUNCTYPE(c.c_void_p,c.c_void_p,c.c_char_p)(
    c.cast(c.pythonapi.PyCapsule_GetPointer,c.c_void_p).value)


@_Life
def _retain(context):
    _owners[context].references += 1


@_Life
def _release(context):
    owner = _owners[context]
    owner.references -= 1
    if owner.references == 0:
        del _owners[context]


@Submit
def _submit(context,body,reply,reply_context):
    owner = _owners[context]
    try:
        response = owner.callback(json.loads(c.string_at(body.data,body.length)))
    except BaseException as error:
        response = dict(version=1,error=f'{type(error).__name__}: {error}')
    encoded = json.dumps(response).encode()
    buffer = c.create_string_buffer(encoded)
    reply(reply_context,0,Bytes(c.cast(buffer,c.c_void_p),len(encoded)))


# Additive public C ABI tails; callback jobs are owned until run/discard.
class JobV2(c.Structure):
    _fields_ = [('resumed', c.c_uint32), ('context', c.c_void_p),
                ('run', _Life), ('discard', _Life)]
Dispatch = c.CFUNCTYPE(c.c_uint32, c.c_void_p, JobV2)
class DomainV2(c.Structure):
    _fields_ = [('version', c.c_uint32), ('size', c.c_uint32), ('pid', c.c_uint32),
                ('context', c.c_void_p), ('retain', _Life), ('release', _Life), ('submit', Dispatch)]
SubmitDomain = c.CFUNCTYPE(None, c.c_void_p, c.POINTER(DomainV2), Bytes, Reply, c.c_void_p)
class FramedV1(c.Structure):
    _fields_ = [('magic', c.c_uint64), ('version', c.c_uint32), ('size', c.c_uint32),
                ('flags', c.c_uint64), ('submit', c.c_void_p)]
class DomainCallsV2(c.Structure):
    _fields_ = [('version', c.c_uint32), ('size', c.c_uint32), ('submit', SubmitDomain)]
class ExportedService(c.Structure):
    _fields_ = [('prefix', ServiceV2), ('framed', FramedV1), ('domain', DomainCallsV2)]
_jobs = {}
_job_ids = itertools.count(1)

@_Life
def _run_job(token):
    context, buffer, length, reply, reply_context = _jobs.pop(token)
    try:
        _submit(context, Bytes(c.cast(buffer, c.c_void_p), length), reply, reply_context)
    finally:
        _release(context)

@_Life
def _discard_job(token):
    context, _, _, reply, reply_context = _jobs.pop(token)
    try:
        error = c.create_string_buffer(b'business domain rejected fixture callback')
        reply(reply_context, 1, Bytes(c.cast(error, c.c_void_p), len(error.value)))
    finally:
        _release(context)

@SubmitDomain
def _submit_domain(context, domain, body, reply, reply_context):
    table = domain.contents
    if table.version != 2 or table.size != c.sizeof(DomainV2) or table.pid != os.getpid():
        error = c.create_string_buffer(b'invalid fixture execution domain')
        reply(reply_context, 1, Bytes(c.cast(error, c.c_void_p), len(error.value)))
        return
    token = next(_job_ids)
    buffer = c.create_string_buffer(c.string_at(body.data, body.length))
    _retain(context)
    _jobs[token] = (context, buffer, body.length, reply, reply_context)
    # The dispatcher consumes the job exactly once, including rejection.
    table.submit(table.context, JobV2(0, token, _run_job, _discard_job))


@_Destructor
def _drop_capsule(capsule):
    table = c.cast(_get_pointer(capsule,_NAME),c.POINTER(ServiceV2)).contents
    _release(table.context)


class CallableService:
    def __init__(self,callback):
        self.callback = callback
        self.references = 1
        context = id(self)
        # This fixture really calls Python: declare PYTHON_RUNTIME, never
        # masquerade as native merely because it exports the C ABI.
        self.table = ExportedService(
            ServiceV2(2,c.sizeof(ExportedService),os.getpid(),2,context,
                c.cast(_retain,c.c_void_p),c.cast(_release,c.c_void_p),_submit),
            FramedV1(0x4f4d4e4946524d31,1,c.sizeof(FramedV1),0,None),
            DomainCallsV2(2,c.sizeof(DomainCallsV2),_submit_domain))
        _owners[context] = self
        new = c.pythonapi.PyCapsule_New
        new.argtypes = [c.c_void_p,c.c_char_p,c.c_void_p]
        new.restype = c.py_object
        self.capsule = new(c.addressof(self.table),_NAME,c.cast(_drop_capsule,c.c_void_p))

    def close(self):
        self.capsule = None
