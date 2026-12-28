# -*- coding: utf-8 -*-
"""设备 HTTPS 证书签发（本地 Root CA）。

- Root CA 私钥/证书保存在 label_data/pki/ 下（label_data 已在 .gitignore，密钥不进仓库）
- 设备本地生成私钥并提交 CSR；这里校验 SAN 后签发服务器证书（SAN 可同时含内网/公网 IP）
- 使用方（手机/电脑）安装一次 root_ca.crt 后，设备换 IP 重签叶子证书无需重新安装
"""
from __future__ import annotations

import datetime as dt
import ipaddress
import logging
import os
import re
import threading
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
PKI_DIR = Path(os.getenv("PKI_DIR", "").strip() or (BASE_DIR / "label_data" / "pki"))
CA_CERT_PATH = PKI_DIR / "root_ca.crt"
CA_KEY_PATH = PKI_DIR / "root_ca.key"
CA_CN = "VisionLab Local Root CA"
CA_ORG = "VisionLab"
CA_DAYS = 3650
LEAF_DAYS = max(30, min(825, int(os.getenv("PKI_LEAF_DAYS", "365") or 365)))
MAX_SANS = 32
MAX_CSR_BYTES = 16384
_LOCK = threading.Lock()


def _allowed_domains() -> list[str]:
    raw = os.getenv("PKI_ALLOWED_DOMAINS", "")
    return [d.strip().lower().rstrip(".") for d in raw.split(",") if d.strip()]


def _dns_allowed(name: str) -> bool:
    """只允许内网/本地可用的 DNS 名：localhost、单标签主机名、或配置白名单域名后缀。"""
    n = (name or "").strip().lower().rstrip(".")
    if not n:
        return False
    if n == "localhost":
        return True
    if "." not in n:
        return True
    return any(n == d or n.endswith("." + d) for d in _allowed_domains())


def _cert_not_before(cert: x509.Certificate) -> dt.datetime:
    v = getattr(cert, "not_valid_before_utc", None)
    if v is not None:
        return v
    return cert.not_valid_before.replace(tzinfo=dt.timezone.utc)


def _cert_not_after(cert: x509.Certificate) -> dt.datetime:
    v = getattr(cert, "not_valid_after_utc", None)
    if v is not None:
        return v
    return cert.not_valid_after.replace(tzinfo=dt.timezone.utc)


def _atomic_write(path: Path, data: bytes, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    if mode is not None:
        try:
            os.chmod(tmp, mode)
        except OSError:
            pass
    os.replace(tmp, path)


def load_root_ca() -> tuple[x509.Certificate, rsa.RSAPrivateKey]:
    """加载已有 Root CA；不存在/损坏/过期时生成新的（私钥仅保存在本地）。"""
    with _LOCK:
        if CA_CERT_PATH.is_file() and CA_KEY_PATH.is_file():
            try:
                cert = x509.load_pem_x509_certificate(CA_CERT_PATH.read_bytes())
                key = serialization.load_pem_private_key(CA_KEY_PATH.read_bytes(), password=None)
                now = dt.datetime.now(dt.timezone.utc)
                bc = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
                ok = (isinstance(key, rsa.RSAPrivateKey)
                      and cert.public_key().public_numbers() == key.public_key().public_numbers()
                      and bc.ca and _cert_not_after(cert) > now + dt.timedelta(days=1))
                if ok:
                    return cert, key
                log.warning("本地 Root CA 校验失败或已过期，重新生成（已安装旧根证书的客户端需重新安装）")
            except Exception as exc:
                log.warning("读取本地 Root CA 失败，重新生成: %s", exc)
        PKI_DIR.mkdir(parents=True, exist_ok=True)
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, CA_CN),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, CA_ORG),
        ])
        now = dt.datetime.now(dt.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(name).issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(days=1))
            .not_valid_after(now + dt.timedelta(days=CA_DAYS))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(
                digital_signature=True, content_commitment=False, key_encipherment=False,
                data_encipherment=False, key_agreement=False, key_cert_sign=True,
                crl_sign=True, encipher_only=False, decipher_only=False,
            ), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()), critical=False)
            .sign(key, hashes.SHA256())
        )
        _atomic_write(CA_KEY_PATH, key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption()), 0o600)
        _atomic_write(CA_CERT_PATH, cert.public_bytes(serialization.Encoding.PEM), 0o644)
        log.info("已生成 Root CA：%s（%s）", CA_CERT_PATH, cert.fingerprint(hashes.SHA256()).hex())
        return cert, key


def root_ca_path() -> Path:
    """确保 Root CA 存在并返回证书文件路径。"""
    if not CA_CERT_PATH.is_file():
        load_root_ca()
    return CA_CERT_PATH


def root_ca_pem() -> str:
    return root_ca_path().read_text(encoding="ascii")


def info() -> dict:
    cert, _ = load_root_ca()
    return {
        "subject": cert.subject.rfc4514_string(),
        "issuer": cert.issuer.rfc4514_string(),
        "sha256": cert.fingerprint(hashes.SHA256()).hex(),
        "not_before": _cert_not_before(cert).timestamp(),
        "not_after": _cert_not_after(cert).timestamp(),
        "download_url": "/api/pki/root.crt",
        "leaf_days": LEAF_DAYS,
    }


def _clean_device_id(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._\-]+", "-", (raw or "").strip())
    return s.strip("-._")[:64] or "cctv-device"


def _extract_sans(csr: x509.CertificateSigningRequest) -> tuple[list[str], list[ipaddress.IPv4Address | ipaddress.IPv6Address]]:
    try:
        ext = csr.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        raise ValueError("CSR 缺少 SAN（IP/域名）扩展")
    dns: list[str] = []
    ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for name in ext.get_values_for_type(x509.DNSName):
        n = (name or "").strip().lower().rstrip(".")
        if n and n not in dns:
            dns.append(n)
    for ip in ext.get_values_for_type(x509.IPAddress):
        if ip not in ips:
            ips.append(ip)
    if len(dns) + len(ips) > MAX_SANS:
        raise ValueError(f"CSR SAN 数量超过上限（{MAX_SANS}）")
    if not dns and not ips:
        raise ValueError("CSR SAN 为空")
    for n in dns:
        if not _dns_allowed(n):
            raise ValueError(f"SAN 域名不允许签发：{n}（仅允许 localhost、单标签主机名或 PKI_ALLOWED_DOMAINS 白名单域名）")
    return dns, ips


def sign_csr(csr_pem: str, device_id: str = "") -> dict:
    """校验设备 CSR 并用 Root CA 签发服务器证书。"""
    if not isinstance(csr_pem, str) or "BEGIN CERTIFICATE REQUEST" not in csr_pem:
        raise ValueError("缺少有效的 CSR（PEM）")
    if len(csr_pem.encode("utf-8", "ignore")) > MAX_CSR_BYTES:
        raise ValueError("CSR 过大")
    try:
        csr = x509.load_pem_x509_csr(csr_pem.encode("utf-8"))
    except Exception as exc:
        raise ValueError(f"CSR 解析失败：{exc}")
    try:
        valid = csr.is_signature_valid
    except Exception:
        valid = True
    if not valid:
        raise ValueError("CSR 签名无效")
    dns, ips = _extract_sans(csr)
    ca_cert, ca_key = load_root_ca()
    now = dt.datetime.now(dt.timezone.utc)
    dev = _clean_device_id(device_id)
    subject = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, dev),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, CA_ORG),
    ])
    sans_items: list[x509.GeneralName] = [x509.DNSName(n) for n in dns] + [
        x509.IPAddress(ip) for ip in ips
    ]
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject).issuer_name(ca_cert.subject)
        .public_key(csr.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=LEAF_DAYS))
        .add_extension(x509.SubjectAlternativeName(sans_items), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(
            digital_signature=True, content_commitment=False, key_encipherment=True,
            data_encipherment=False, key_agreement=False, key_cert_sign=False,
            crl_sign=False, encipher_only=False, decipher_only=False,
        ), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(csr.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_cert.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    log.info("已签发设备证书 device=%s sans=ips:%s dns:%s serial=%s",
             dev, [str(i) for i in ips], dns, format(cert.serial_number, "x"))
    return {
        "cert": cert.public_bytes(serialization.Encoding.PEM).decode("ascii"),
        "ca": root_ca_pem(),
        "serial": format(cert.serial_number, "x"),
        "not_before": _cert_not_before(cert).timestamp(),
        "not_after": _cert_not_after(cert).timestamp(),
        "sans": {"dns": dns, "ip": [str(i) for i in ips]},
        "device_id": dev,
    }
