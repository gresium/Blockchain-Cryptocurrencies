# CRYPTO SELF-CUSTODY AND PRIVACY — FIELD MANUAL

**Version:** November 2026 (with device settings reference and DIY builds)
**Purpose:** Hold crypto assets securely in your own custody, keep your holdings and identity private, and stay inside the law.
**Handling:** This manual contains no secrets. The forms in Section 30 are designed so that **no seed, passphrase or PIN is ever written on them**.

Companion documents: **privacy-and-anonymity-tools.md**, **anonymous-access-and-submission.md** (Tails, Tor), **home-security-in-depth.md** (physical protection, safes), **physical-security.md**.

**Scope.** Self-custody security, privacy and lawful acquisition with minimal personal data. This manual does **not** cover laundering, evading sanctions, hiding assets from tax authorities, or getting around anti-money-laundering rules. Privacy is legal. Concealing crime is not. **Taxes are owed whether or not an exchange knows your name.**

This is not financial, tax or legal advice.

**Markers**

| Marker | Meaning |
|---|---|
| **[MUST]** | Non-negotiable. Skipping it is how funds get lost. |
| **[SHOULD]** | Strongly recommended. |
| **[RISK]** | Common mistake. Read twice. |

---

## Contents

**Part I: Doctrine**
0. [Situation](#0-situation)
1. [Threat Model](#1-threat-model)
2. [Core Rules](#2-core-rules)
3. [Tiered Custody](#3-tiered-custody)

**Part II: Wallets**
4. [Wallet Types](#4-wallet-types)
5. [Hardware Wallets Compared](#5-hardware-wallets-compared)
6. [Buying and Initialising a Hardware Wallet](#6-buying-and-initialising-a-hardware-wallet)
7. [Hot Wallets](#7-hot-wallets)
8. [Raspberry Pi: SeedSigner and Your Own Node](#8-raspberry-pi-seedsigner-and-your-own-node)
9. [Flipper Zero as a Wallet: Assessment](#9-flipper-zero-as-a-wallet-assessment)

**Part III: Keys and Backups**
10. [Seed Phrases](#10-seed-phrases)
11. [Metal Backups and Storage](#11-metal-backups-and-storage)
12. [The Passphrase](#12-the-passphrase)
13. [Multisig](#13-multisig)
14. [Inheritance and Incapacity](#14-inheritance-and-incapacity)

**Part IV: Operations**
15. [Transaction Security](#15-transaction-security)
16. [EVM Chains: Approvals and Blind Signing](#16-evm-chains-approvals-and-blind-signing)
17. [Exchange Accounts](#17-exchange-accounts)
18. [Devices and Network](#18-devices-and-network)

**Part V: Privacy**
19. [How Holdings Get Traced](#19-how-holdings-get-traced)
20. [On-Chain Privacy Hygiene](#20-on-chain-privacy-hygiene)
21. [Privacy Technologies and Their Legal Status](#21-privacy-technologies-and-their-legal-status)
22. [Acquiring Crypto With Minimal Personal Data](#22-acquiring-crypto-with-minimal-personal-data)
23. [Keeping Your Holdings Private](#23-keeping-your-holdings-private)

**Part VI: Physical Threats, Law, Procedures**
24. [Wrench Attacks and Coercion](#24-wrench-attacks-and-coercion)
25. [Legal and Tax](#25-legal-and-tax)
26. [Lessons From Real Incidents](#26-lessons-from-real-incidents)
27. [Common Mistakes](#27-common-mistakes)
28. [Procedures](#28-procedures)
29. [Maintenance Schedule](#29-maintenance-schedule)
30. [Forms](#30-forms)
31. [Resources](#31-resources)
32. [Pocket Card](#32-pocket-card)

**Annexes**
- [Annex A: Device Settings Reference](#annex-a-device-settings-reference)
- [Annex B: DIY Builds](#annex-b-diy-builds)

---

# PART I: DOCTRINE

## 0. Situation

- **Physical attacks on holders are rising.** Chainalysis (August 2026): successful violent thefts topped **$30 million in the first half of 2026**, after a 2025 full-year record of $58 million. **France** went from about 1.9 attacks a month in 2025 to about **4.6 a month** in early 2026. The main driver cited is **data compromise**: a tax official allegedly sold dossiers on crypto holders, and the crypto tax tool Waltio was breached (about 50,000 users) in January 2026 ([The Block](https://theblock.co/post/410984/more-than-30-million-stolen-in-violent-crypto-attacks-in-2026-as-france-emerges-as-wrench-attack-hotspot-chainalysis)). **Every database that links your name to your holdings is a physical risk.**
- **New hardware.** In October 2025, Trezor launched the **Safe 7** (TROPIC01, described as the first fully auditable security chip, plus a second chip; Bluetooth). Ledger launched the **Nano Gen5** (E Ink touch screen, Bluetooth, NFC, Recovery Key card), renamed Ledger Live to **Ledger Wallet**, and ended Nano S support in June 2025 ([ForkLog](https://forklog.com/en/news/ledger-and-trezor-unveil-next-generation-hardware-wallets)). Reports of a possibly tampered device from a third-party seller underline the rule: **buy direct**.
- **Privacy tool prosecutions.** A Samourai Wallet co-founder was sentenced to **five years** in November 2025 after pleading guilty to a money-transmission charge ([Gizmodo](https://gizmodo.com/privacy-focused-bitcoin-developer-gets-5-year-prison-sentence-2000683106)). A Tornado Cash developer was convicted in August 2025 of conspiracy to run an unlicensed money-transmitting business. The retrial on the laundering and sanctions counts was moved to **April 2027** ([Cointelegraph](https://cointelegraph.com/news/roman-storm-retrial-delayed-april-2027)).
- **EU:** the Anti-Money Laundering Regulation bars banks and crypto service providers from keeping anonymous accounts or handling **anonymity-enhancing coins** (such as Monero and Zcash) from **2027** ([Cointelegraph](https://cointelegraph.com/news/eu-crypto-ban-anonymous-privacy-tokens-2027)). DAC8 tax reporting by crypto platforms has applied since 1 January 2026.
- **Switzerland:** the crypto information-exchange rules (CARF) entered law on 1 January 2026, but **international exchange is delayed to 2027 at the earliest**, with partner states still undecided ([Cointelegraph](https://cointelegraph.com/news/switzerland-delays-crypto-tax-info-sharing-until-2027)).

---

## 1. Threat Model

| Threat | How it happens | Primary defence |
|---|---|---|
| **Phishing and fake apps** | Fake wallet apps, fake support, fake websites asking for your seed | **No one ever needs your seed.** Verified sources only. |
| **Malware** | Clipboard swapping, keyloggers, malicious browser extensions | Verify the address on the hardware screen. Dedicated device. |
| **Address poisoning** | Look-alike addresses planted in your transaction history | Never copy addresses from history. Verify the full address. |
| **Malicious signatures** (EVM) | Approvals and "permit" signatures that drain tokens | No blind signing. Revoke approvals (Section 16). |
| **Supply chain** | Tampered device, pre-filled seed card, compromised software update | Buy direct. Generate the seed on the device. Verify software. |
| **Seed backup theft** | Someone finds your words | Passphrase, multisig, secure storage |
| **Loss** | Fire, flood, forgetting the passphrase, death | Metal backups, recovery drills, inheritance plan |
| **Custodian failure** | Exchange hack, insolvency, freeze | Self-custody for savings |
| **Data leaks** | Exchange, hardware vendor or tax-tool customer database leaked | Minimal data, aliases, pickup-point deliveries |
| **Wrench attack** | Physical coercion at home or in public | Don't be known as a holder. Make it impossible to comply alone (Section 24). |
| **Insider / household** | Someone close finds backups or watches you enter a PIN | Safes, discretion, passphrase |
| **Chain analysis** | Your transactions are clustered and linked to your identity | Privacy hygiene (Part V) |
| **Legal risk** | Tainted coins, frozen deposits, tax errors | Know your counterparties. Keep records. |

---

## 2. Core Rules

1. **[MUST]** Your seed phrase never touches a device connected to the internet: no photo, no cloud, no notes app, no email, no password manager for large amounts.
2. **[MUST]** No one legitimately asks for your seed. Not support, not "verification", not an airdrop.
3. **[MUST]** Verify every receiving and sending address **on the hardware wallet screen**, in full.
4. **[MUST]** Buy hardware wallets **directly from the manufacturer**. Generate the seed on the device yourself.
5. **[MUST]** Test recovery before putting significant funds on a wallet.
6. **[MUST]** Never blind-sign.
7. **[MUST]** Tell no one what you hold.
8. **[SHOULD]** Tier your holdings: hot for spending, cold for savings, multisig for the vault.
9. **[SHOULD]** Run your own node, or at least connect wallets through Tor.
10. **[SHOULD]** Keep records for tax. Privacy isn't tax avoidance.

---

## 3. Tiered Custody

| Tier | Purpose | Amount | Setup |
|---|---|---|---|
| **Hot** | Spending, testing, daily use | What you'd carry in a wallet | Mobile or desktop software wallet |
| **Cold** | Savings | Medium | Hardware wallet + metal backup + passphrase |
| **Vault** | Long-term, large amounts | Large | 2-of-3 multisig, different vendors, different locations |
| **Exchange** | Trading only | Only what you're actively trading | Hardware security key, withdrawal allowlist |

**Rule:** money flows **down** the tiers (exchange to hot to cold to vault) quickly. Large amounts never sit on an exchange or in a hot wallet.

---

# PART II: WALLETS

## 4. Wallet Types

| Type | Keys held by | Online? | Security | Use |
|---|---|---|---|---|
| **Custodial (exchange)** | The company | Yes | Their security, their solvency | Trading only |
| **Mobile hot wallet** | You, on your phone | Yes | Phone security | Small spending amounts |
| **Desktop hot wallet** | You, on your computer | Yes | Computer security | Coordinator for hardware wallets; small amounts |
| **Browser extension** | You, in the browser | Yes | **Weakest**: browser attack surface, drainer sites | EVM apps, small amounts only |
| **Hardware wallet** (USB/Bluetooth) | Secure chip in the device | Connected for signing | Strong | Savings |
| **Air-gapped signer** (QR / microSD) | Device that never connects | No | Strongest single-sig | Savings, multisig keys |
| **Multisig** | Several devices | Mixed | No single point of failure | Vault |
| **Paper wallet** (single private key printed) | Paper | No | **Obsolete**: printing risks, partial spend errors | **Don't use** |

---

## 5. Hardware Wallets Compared

### Main options

| Device | Coins | Connection | Open source | Notable |
|---|---|---|---|---|
| **Trezor Safe 3 / Safe 5** | Multi-coin | USB | Firmware open | Secure element added (older Trezor One/Model T had none). Shamir backup (SLIP-39). |
| **Trezor Safe 7** (Oct 2025) | Multi-coin | USB, Bluetooth | Firmware open; auditable TROPIC01 chip | Dual-chip architecture, colour touch screen |
| **Ledger Nano S Plus / Nano X / Flex / Stax / Nano Gen5** | Multi-coin (widest) | USB; Bluetooth on most newer models; NFC on some | Apps open, **secure-element firmware closed** | Certified secure element. Optional **Ledger Recover** (seed shares held by custodians, with ID verification). |
| **Coldcard Mk4 / Q** | Bitcoin only | **Air-gapped** (microSD; QR on Q) | Code viewable | Dual secure elements, **Trick PINs** (duress wallet, wipe/brick PIN), anti-phishing PIN words |
| **BitBox02** (Shift Crypto, Zurich) | Multi or Bitcoin-only edition | USB-C | Open source | Secure chip, simple setup, microSD backup option |
| **Blockstream Jade / Jade Plus** | Bitcoin + Liquid | USB, Bluetooth, **QR air-gap** | Open source | "Virtual secure element" (blind oracle) |
| **Foundation Passport** | Bitcoin only | **Air-gapped** (QR, microSD) | Open source | Designed for air-gapped multisig |
| **Keystone 3 Pro** | Multi-coin | **Air-gapped** (QR) | Open source firmware | Multiple secure elements |
| **SeedSigner** (DIY) | Bitcoin only | **Air-gapped** (QR camera) | Open source | Raspberry Pi Zero, **stateless** (Section 8) |

### Choosing

| If you want… | Choose |
|---|---|
| Many coins, easiest app ecosystem | Ledger or Trezor |
| Fully open-source firmware | Trezor, BitBox02, Jade, Passport, Keystone, SeedSigner |
| Bitcoin only, maximum security features | Coldcard, Passport, BitBox02 Bitcoin-only |
| Air-gapped (never plugged in) | Coldcard, Passport, Keystone, Jade (QR), SeedSigner |
| A Swiss-made device | BitBox02 |
| Duress and wipe PINs | Coldcard (Trick PINs) |
| Multisig vault keys | **Different vendors** for each key (Section 13) |

### Notes
- **Bluetooth and NFC** add convenience and attack surface. If the device allows it, **turn wireless off** for the cold tier.
- **Ledger Recover** is optional. If enabled, your seed can be split and stored with third parties after **ID verification**, which defeats a privacy-focused setup. **Leave it off** for this manual's goals.
- **Older Trezors without a secure element** (One, Model T) are vulnerable to physical extraction by a lab with the device in hand. A **strong passphrase** mitigates this (Section 12).
- **Discontinued devices** (such as the Nano S since 2025) get no new app updates. Plan migration.

---

## 6. Buying and Initialising a Hardware Wallet

### Buying [MUST]
- **Directly from the manufacturer's official shop.** No marketplaces, no resellers, no "pre-configured" devices, no second-hand.
- **Delivery:** to a **pickup point or office**, not your home. Vendor customer databases have leaked (Ledger 2020), and leaked addresses lead to doorsteps.
- **Name and email:** a neutral name where legal, and an **email alias** (SimpleLogin/addy.io).
- **Payment:** the vendor will know whatever you pay with. Weigh card convenience against privacy.

### On arrival
- [ ] Check the packaging and tamper seals against the manufacturer's description.
- [ ] **[RISK]** If the box contains a **recovery card already filled with words**, it's a scam. Don't use the device. Contact the manufacturer.
- [ ] Install the companion software **only from the official site** (type the address, don't search).
- [ ] Run the **genuine-device / firmware authenticity check** the manufacturer provides.

### Initialisation [MUST]
1. **Offline and alone.** Phone away, no cameras (including smart home cameras), curtains closed.
2. Update firmware to the latest **official** version.
3. **Create a new wallet on the device.** The device generates the seed. Never import a seed someone gave you.
4. Write the **24 words** on the paper card **in order**, with clear handwriting. Double-check every word against the device.
5. Set a **PIN**: long (8+ digits), not a date, not used anywhere else.
6. Set a **passphrase** if this is the cold tier (Section 12).
7. **Recovery drill** with a small amount (Section 28, Procedure G) **before** funding.
8. Transfer the words to **metal** (Section 11). Then destroy the paper (P-5 or higher; home-security-in-depth.md, Section 20), or keep it in the safe as a temporary second copy.

---

## 7. Hot Wallets

| Wallet | Platform | Coins | Notes |
|---|---|---|---|
| **Sparrow** | Desktop | Bitcoin | Coin control, labels, Tor, own-node connection, multisig coordinator, hardware wallet support. **Recommended coordinator.** |
| **Electrum** | Desktop (included in Tails) | Bitcoin | Mature, hardware wallet support, Tor-capable |
| **Nunchuk** | Mobile/desktop | Bitcoin | Multisig-focused, hardware wallet support |
| **BlueWallet** | Mobile | Bitcoin, Lightning | Watch-only and spending wallets |
| **Phoenix** | Mobile | Bitcoin Lightning | Self-custodial Lightning |
| **Cake Wallet** | Mobile/desktop | Monero, Bitcoin, others | Monero, Bitcoin Silent Payments |
| **Feather** | Desktop | Monero | Lightweight, Tor, works in Tails |
| **Rabby** | Browser/mobile | EVM | Transaction simulation and warnings before signing |
| **MetaMask** | Browser/mobile | EVM | Most common. Default RPC provider (Infura) sees your IP and addresses. |

### Hot wallet rules
- [ ] **Small amounts only.** Assume a hot wallet will eventually be compromised.
- [ ] Separate hot wallet **per purpose** (spending, testing, dApps).
- [ ] Phone: current OS, Lockdown Mode or GrapheneOS for high risk (privacy-and-anonymity-tools.md), no sideloaded apps.
- [ ] Browser extension wallets in a **separate browser profile** used only for crypto, with no other extensions.
- [ ] Download only from official sites. Fake wallet apps appear in app stores regularly.

---

## 8. Raspberry Pi: SeedSigner and Your Own Node

The Raspberry Pi has two legitimate roles in a secure setup: an **air-gapped signer** (SeedSigner) and **your own node** (privacy).

### 8.1 SeedSigner (air-gapped signer)

**What it is:** open-source software that turns a Raspberry Pi Zero, a small screen and a camera into a Bitcoin signing device. It communicates **only by QR codes**.

**Hardware**

| Part | Specification |
|---|---|
| Board | **Raspberry Pi Zero v1.3** — **no WiFi, no Bluetooth** (preferred). Other Pis work but have radios. |
| Screen | Waveshare 1.3" LCD HAT, **240x240** version only |
| Camera | Pi Zero-compatible camera (OV5647 sensor modules tested) |
| Storage | microSD card with the verified SeedSigner image |
| Case | Open-source 3D-printed case designs, or bought pre-assembled |

**Design**
- **Stateless:** the seed lives only in memory while powered. **Power off = seed gone from the device.** You load it each time from your metal backup or a **SeedQR** (a QR code of your seed, hand-transcribed on a template).
- **Air-gapped:** receives data only through the camera, sends data only by showing QR codes.
- **PSBT signing:** the coordinator (Sparrow, Nunchuk, Keeper, BlueWallet, Specter) creates an unsigned transaction and shows it as a QR. SeedSigner scans it, shows the details, signs, and displays the signed QR back.
- Supports single-sig and **multisig**, Taproot, native and nested SegWit.

**Build and use [MUST]**
1. Buy components from **different shops**, paid normally. No one shop sees the full device.
2. Download the image from the **official repository**. **Verify the GPG signature and SHA-256 hash** before writing it to the SD card.
3. After boot, the SD card can be **removed** so nothing is written to it.
4. **Generate the seed with dice or camera entropy** on the device, or load your existing seed.
5. **[RISK]** A **SeedQR is your seed.** Treat it exactly like the 24 words: metal or secure paper, safe, never photographed.
6. Export the **xpub** (public key) by QR to the coordinator, which creates a **watch-only** wallet.
7. To spend: coordinator, then QR, then SeedSigner check and sign, then QR, then coordinator broadcasts.

**Strengths:** cheap, fully open, no secret stored on the device, no radios (Pi Zero v1.3), excellent as one key in a multisig.
**Weaknesses:** no secure element (irrelevant while it's off, since it's stateless), DIY build quality, you handle the seed at every use (do it privately).

### 8.2 Your own node (privacy)

**Why:** a wallet that queries someone else's server tells that server **all your addresses and your IP address**. Your own node removes that link.

| Component | Options |
|---|---|
| Hardware | Raspberry Pi 5 (8 GB) or a small mini-PC, **2 TB SSD**, wired network, UPS |
| Node platform | **Umbrel**, **Start9 (StartOS)**, **RaspiBlitz**, **myNode** |
| Bitcoin node | Bitcoin Core (or Knots) |
| Wallet server | **Fulcrum** or **electrs** (lets Sparrow, Electrum and BlueWallet connect privately) |
| Block explorer | Self-hosted **mempool** (check your own transactions without telling a public site) |
| Lightning (optional) | LND or Core Lightning |
| Access | Local network, or remotely **over Tor only** |

**Rules**
- [ ] Node on its own network segment, firewall in front (home-security-in-depth.md, Section 27).
- [ ] **Never expose admin interfaces to the internet.** Remote access over Tor or your own VPN only.
- [ ] Sparrow and Electrum point to **your** server. Disable public server fallback.
- [ ] Look up your transactions **only** on your own explorer.
- [ ] Back up node configuration and Lightning channel backups (static channel backups) encrypted.

---

## 9. Flipper Zero as a Wallet: Assessment

### What exists
- **FlipBIP**, a community app for Flipper Zero, generates BIP39 seeds (12, 18 or 24 words) and derives addresses for several coins (BTC, ETH, DOGE, transparent ZEC, XMR). It supports a BIP39 passphrase.
- It stores the wallet **encrypted on the Flipper's SD card**. In "Enclave" mode the key stays in the Flipper's secure enclave, so the data can't be moved to another Flipper. "Legacy" mode uses a key built into the app (clones without an enclave always use Legacy).
- The author **strongly recommends** a BIP39 passphrase kept separately from the Flipper.

### Assessment

| Factor | Dedicated hardware wallet / SeedSigner | Flipper Zero + FlipBIP |
|---|---|---|
| Purpose-built for keys | Yes | No: a general-purpose radio and hacking multitool |
| Radios | None (air-gapped) or minimal | Sub-GHz, NFC, RFID, infrared, Bluetooth |
| Third-party apps beside the wallet | None | Many. Any app can access the SD card. |
| Independent security review for wallet use | Yes, for major devices | No |
| Transaction review and signing on screen | Yes | Not designed as a reviewed signing device |
| Seed storage | Secure element or stateless | Encrypted file on SD card |
| Border and legal risk | None | Flipper devices draw attention; some countries have seized or restricted them |

### Verdict
- **Not for real funds.** It's an interesting experiment and a learning tool.
- **If you experiment:** test amounts only, passphrase always, no other apps installed, offline.
- **The Raspberry Pi route that actually works** is **SeedSigner** (Section 8.1). Combining a Flipper with a Raspberry Pi doesn't add security. It adds complexity and attack surface.

---

# PART III: KEYS AND BACKUPS

## 10. Seed Phrases

- **24 words (BIP39)** encode your master key. Anyone with them (plus your passphrase, if set) owns your funds.
- **Never digital:** no photo, cloud, notes app, email, messenger or printer. **[RISK]** Phone photo galleries sync to cloud services automatically.
- **Never split one seed into halves** (words 1–12 here, 13–24 there). Each half drastically weakens security. Use multisig or SLIP-39 Shamir instead.
- **Never type the seed into a computer or phone**, except into a hardware wallet during recovery.
- **Write the words in order and number them.** Check the spelling against the BIP39 word list. The first four letters of each word are unique.
- **Seed-check tools** that ask you to type your words are **always** scams.

---

## 11. Metal Backups and Storage

### Why metal
Paper burns at house-fire temperatures and dissolves in water. Stamped or engraved **steel or titanium** survives both.

| Method | Notes |
|---|---|
| **Stamped plates** (letter punches on steel/titanium) | Durable, cheap, no moving parts |
| **Tile/capsule systems** (letter tiles in a frame) | Easy, but tiles can fall out if badly closed; check the seal |
| **Engraved plates** | Durable. Keep engraving equipment private. |

Store only the **first four letters** of each word: they're unique and that's enough.

### Storage [MUST]
- **Primary backup:** in your home safe (EN 1143-1 rated, anchored, alarmed — home-security-in-depth.md, Section 19), **not labelled** "seed" or "crypto".
- **Second backup** in a **different location**: bank safe-deposit box, or a trusted, separate location.
- **Passphrase stored separately** from the seed (Section 12). Never in the same location.
- **Nobody watches you write, stamp or retrieve it.** No cameras in the room.
- **Inspect yearly:** legible, complete, in place (Form 3).

---

## 12. The Passphrase

A **BIP39 passphrase** (sometimes called the "25th word") is an extra secret combined with your seed. **Seed + passphrase = a completely different wallet.**

### What it protects against
- **Theft of the seed backup:** the thief gets only the wallet without a passphrase.
- **Physical extraction** from a device with weak hardware (older Trezors).
- **Coercion:** see the decoy approach below.

### Rules [MUST]
- **Strong:** at least 6 random words, or a long random string. Not a quote, name or date.
- **Exact:** case, spaces and symbols matter. "Tiger" and "tiger" are different wallets.
- **Stored separately** from the seed: different location, different form (memory plus a separate metal or paper copy in a different place).
- **Test** recovery with seed + passphrase before funding.
- **[RISK]** **Lose the passphrase and the funds are gone.** No one can reset it.

### Decoy wallet
- Keep a **small, believable amount** on the wallet **without** a passphrase (or with a decoy passphrase).
- Under coercion, that wallet can be revealed. The real holdings sit behind the real passphrase.
- Coldcard's **Trick PINs** provide a similar duress function at the device level.
- **This doesn't guarantee safety.** Attackers may know or guess your holdings. **Your life comes first** (Section 24).

---

## 13. Multisig

**2-of-3 multisig:** three keys exist, any two can spend. Losing one key or having one stolen doesn't lose or steal the funds.

### Design [MUST]
- **Three different hardware vendors** (for example Coldcard + Trezor + SeedSigner/BitBox02), so one vendor bug or supply-chain compromise can't take two keys.
- **Three different locations.** No single place holds two keys. Example: home safe, bank box, trusted second location or professional key holder.
- **Each key has its own metal seed backup**, stored with or near that key's location, never two together.
- **Coordinator:** Sparrow (desktop), Nunchuk, or Specter. Ideally connected to your own node.

### The wallet configuration (descriptor) [MUST]
- Multisig needs the **wallet descriptor / configuration file**: the public keys (xpubs), derivation paths and the script type.
- **Without it, two seeds may not be enough to recover easily.**
- Back up the descriptor with **every** key location (it's not secret enough to steal funds, but it reveals your holdings — handle as CONFIDENTIAL), plus encrypted digital copies.

### Collaborative custody
- Services (Casa, Unchained, Nunchuk and others) hold one key and help with recovery and inheritance. **They require identification**, so there's a trade-off between privacy and recoverability.
- A professional key holder also makes it **impossible for you to move funds alone under duress**, which is useful against coercion (Section 24).

### Shamir (SLIP-39)
- Trezor supports splitting a seed into shares (for example 2-of-3).
- **Difference from multisig:** the full seed exists on one device when created and when used. Multisig never brings keys together.
- Good for **backup distribution**. Multisig is better for the **vault**.

---

## 14. Inheritance and Incapacity

If you die or are incapacitated, your funds are lost unless someone **can** recover them, and **only** the right person can.

### Letter of instruction (no secrets inside)
- Which assets exist (in general terms) and in which wallet types.
- **Where** devices and backups are, without the secrets themselves.
- Which software to use and how recovery works in principle.
- Who to contact: a trusted technical person, your lawyer, a collaborative custody service if used.
- Kept with your lawyer or in the safe, updated yearly (Form 4).

### Structures
- **Multisig with a key held by your lawyer or a trusted person**, plus written instructions.
- **Collaborative custody** with an inheritance service.
- **Will:** mention crypto assets so the estate knows they exist. **Never put seeds or passphrases in a will.** Wills can become public or pass through many hands.

### Test
Walk the trusted person through a **dry run** with a test wallet: can they actually recover it with the instructions?

---

# PART IV: OPERATIONS

## 15. Transaction Security

### Sending [MUST]
1. Get the recipient address from a **trusted channel**, not from your transaction history, and not from an unverified message.
2. **[RISK] Address poisoning:** attackers send tiny transactions from addresses that look like yours or your contacts' (same first and last characters). **Never copy addresses from your history.**
3. Paste the address, then **compare it in full on the hardware wallet screen**: every character, not just the start and end.
4. Check **amount, fee and network/chain** on the device.
5. For new recipients or large amounts: **test transaction** first, confirm receipt through a separate channel, then send the rest.
6. **Clipboard malware** swaps copied addresses. The hardware screen check catches it. The computer screen doesn't.

### Receiving
1. Generate a **new address** for every receipt (wallets do this automatically).
2. **Verify the receiving address on the hardware wallet screen** before giving it out.
3. Share it through a channel you trust. Avoid public posting.

### Fees and confirmations
- Use your own node or a trusted fee estimate. Rush-fee scams ("pay a fee to unlock your funds") are always scams.
- Wait for adequate confirmations before treating large incoming amounts as final.

---

## 16. EVM Chains: Approvals and Blind Signing

Ethereum and similar chains allow smart contracts to move your tokens **after** you've signed an approval.

| Risk | Rule |
|---|---|
| **Unlimited approvals** | Approve only the exact amount needed |
| **Permit / off-chain signatures** | A "free" signature can authorise a drain. **Read what you sign.** |
| **Blind signing** | The device shows only a hash, not what it does. **Never.** If the wallet can't show readable details (clear signing), don't sign. |
| **Drainer sites** | Fake airdrops, fake mints, cloned dApp sites. Bookmarks only, no links from messages. |
| **Old approvals** | Review and revoke regularly (for example revoke.cash, or the wallet's built-in tools) |
| **Simulation** | Use wallets that simulate transactions before signing (Rabby, others) |
| **Unknown tokens in your wallet** | Airdropped "tokens" with links are bait. Don't interact. |

**Separation:** one cold EVM account for holding (never connected to dApps), one hot account for dApps with small amounts.

---

## 17. Exchange Accounts

If you use regulated exchanges (with identification):
- [ ] **Hardware security keys** for login. **No SMS 2FA.**
- [ ] **Withdrawal address allowlist** with a time lock for new addresses.
- [ ] **Anti-phishing code** in exchange emails, if offered.
- [ ] **Unique email alias** per exchange, no reuse.
- [ ] **Withdraw promptly** to self-custody (Section 3).
- [ ] **[RISK]** Exchange support staff can be bribed (Coinbase, 2025). Treat any "support" contact as hostile. Never move funds on instructions from someone who contacted you.
- [ ] Assume your **KYC data will leak one day**. Give only what's required. Don't link more accounts than needed.

---

## 18. Devices and Network

| Element | Recommendation |
|---|---|
| **Coordinator computer** | Dedicated laptop or Tails (includes Electrum). Full-disk encryption. No other use. |
| **Phone** | Hot wallet only. Lockdown Mode / GrapheneOS for high risk. |
| **Network** | Your own node (Section 8.2). Wallets over **Tor**. |
| **Browser** | Separate profile for crypto, bookmarks only, no extensions besides the wallet |
| **Email** | Alias per service, private provider |
| **Phone number** | Never your main number on crypto services. Carrier port-out PIN (privacy-and-anonymity-tools.md). |
| **Software** | Official sources, signatures verified where offered, updates promptly but not blindly (check release notes and announcements) |

---

# PART V: PRIVACY

## 19. How Holdings Get Traced

- **Bitcoin is transparent:** every transaction is public forever. Addresses are pseudonyms. Once one is linked to you, analysis spreads outward.
- **Common heuristics** chain-analysis firms use:
  - **Common input ownership:** inputs spent together are assumed to belong to one owner.
  - **Change detection:** the "change" output is identified and followed.
  - **Address reuse** links all payments to one address.
  - **Round amounts, timing and amount patterns.**
- **Identity links:** exchanges (KYC), merchants with shipping addresses, public posts of addresses, donation addresses, and wallets querying third-party servers.
- **Account-model chains (Ethereum etc.):** one address holds everything. Every transaction, NFT and approval is visible on one public page. ENS names often link directly to real identities.

---

## 20. On-Chain Privacy Hygiene

These practices are lawful and protect you from profiling, targeting and data leaks.

| Practice | Why |
|---|---|
| **New address for every receipt; never reuse** | Reuse links all payments together |
| **Own node + Tor** | Third-party servers don't learn your addresses or IP |
| **Coin control** (choose which coins to spend, in Sparrow or Electrum) | Avoids merging unrelated coins and revealing your total |
| **Label every coin** (source, date) | You know what you're combining. Also needed for tax records. |
| **Don't merge** coins from identified sources (exchange withdrawals) with coins from unrelated sources | Merging links your identified history to everything else |
| **Separate wallets per purpose** | Savings, spending and business never touch |
| **Never share your xpub** | It reveals all past and future addresses of that wallet |
| **Private block explorer** | Looking up your own address on a public explorer links it to your IP |
| **Lightning for payments** | Off-chain payments reveal less than on-chain ones |
| **Silent Payments** (BIP352) where supported | A reusable static address without public on-chain linking |
| **No public address posting** | Donation pages and social profiles are permanent links |
| **EVM: separate accounts**, no ENS tied to your identity, private RPC (own node or via Tor) | One account reveals everything |

---

## 21. Privacy Technologies and Their Legal Status

| Technology | What it does | Status and risk |
|---|---|---|
| **CoinJoin** | Several users combine transactions so inputs and outputs can't be easily matched | Software exists. **Legal risk:** developers of mixing-related wallets have been prosecuted in the US (Samourai, 2025). The largest coordinator (Wasabi's former operator) shut down in 2024. **Exchanges may freeze or question coins with CoinJoin history.** Get legal advice in your jurisdiction. |
| **PayJoin** | Sender and receiver both contribute inputs, which breaks the common-input assumption | Looks like a normal transaction. Limited wallet support. |
| **Lightning Network** | Off-chain payments through channels | Mainstream. Channel opens and closes are on-chain. |
| **Silent Payments** | Static reusable address without on-chain linkability | Growing wallet support |
| **Monero (XMR)** | Private by default: hides sender, receiver and amount | **Legal to hold** in most countries. **Delisted** by many exchanges. **EU: service providers may not handle it from 2027.** Expect friction converting to and from regulated platforms. |
| **Zcash (ZEC)** shielded | Optional privacy (shielded pool) | Same EU restriction from 2027 |
| **Mixers / tumblers** (custodial) | A service takes your coins and returns others | **High legal risk.** Several have been sanctioned and their operators prosecuted. **Don't use.** |

**Principle:** privacy tools for **lawful funds** are legal in most places, but their legal status is shifting and regulated platforms increasingly reject coins linked to them. Use them only with a clear understanding of local law, and keep records showing the **lawful origin** of your funds.

---

## 22. Acquiring Crypto With Minimal Personal Data

**Why minimise:** every database that links your name, address and holdings can leak. Leaked crypto-holder data is the main driver of the 2025–2026 wave of physical attacks (Section 0).

**What this isn't:** "no KYC" doesn't mean "no tax" or "no law". Regulated providers must identify customers above legal thresholds. Splitting purchases deliberately to stay under thresholds ("structuring") can itself be an offence, and linked transactions are usually aggregated anyway.

### Lawful options

| Option | How it works | Privacy | Risks |
|---|---|---|---|
| **Swiss low-threshold services** | Some Swiss apps sell bitcoin via **bank transfer** with reduced identification below the FINMA threshold (CHF 1,000 per day for linked transactions) | Your **bank** knows. The app collects less. | Limits, changing conditions. Not anonymous. |
| **P2P marketplaces** (Bisq, RoboSats, Peach, Hodl Hodl) | Trade directly with another person. The platform doesn't hold funds or collect ID. Escrow via multisig or Lightning. | The counterparty learns what your payment method reveals (a bank transfer shows your name) | Counterparty fraud, chargeback scams, **coins with unknown history** (could be frozen later) |
| **Bitcoin ATMs** | Cash for bitcoin, with limits | Cameras, phone verification common | High fees. **ATM scams** target vulnerable people. Limits apply. |
| **Earning crypto** | Payment for goods or services | Depends on the payer | **Taxable income.** Record it. |
| **Mining** | Earning new coins | Pool may require an account | Electricity cost. **Taxable.** |
| **Cash in person** | Meet a private seller | High privacy | **[RISK] Robbery setups.** Meet only in safe public places (bank lobbies). Never at home. Bring no extra funds. |

### Rules
- [ ] **Keep records** of every acquisition: date, amount, price, counterparty type, method (Form 2).
- [ ] **Know your counterparty** as far as possible. Coins from criminal sources can be traced and frozen later, with you holding them.
- [ ] **Never** use someone else's account or act as an intermediary for others ("money mule").
- [ ] **Never** deal with sanctioned persons, platforms or jurisdictions.
- [ ] Coins from minimal-data sources **stay separate** from coins from identified sources (Section 20).

---

## 23. Keeping Your Holdings Private

| Exposure | Rule |
|---|---|
| **Talking** | Don't tell friends, colleagues, dates or family members what you hold. "I lost it all" is the safest public answer. |
| **Social media** | No screenshots of portfolios, no gains posts, no hardware wallet photos, no "crypto" in your bio. Remove old posts. |
| **Merchandise** | No crypto clothing, stickers or car decals. |
| **Meetups and conferences** | Use a first name or alias, no amounts, no public photos. Conference attendee lists have leaked. |
| **Deliveries** | Hardware wallets and backup plates to pickup points or the office. Packaging in the bin reveals what you bought: shred labels, flatten boxes. |
| **Tax tools and portfolio apps** | **They hold your full portfolio linked to your identity** (the Waltio breach). Prefer offline record-keeping (Sparrow labels, a local spreadsheet) or minimal-data tools. |
| **Household** | Need-to-know. Partner informed for inheritance, children not. |
| **Address** | Home address protection (home-security-in-depth.md, Section 4) |
| **Phone and email** | Aliases for all crypto services |

---

# PART VI: PHYSICAL THREATS, LAW, PROCEDURES

## 24. Wrench Attacks and Coercion

A wrench attack is physical coercion to force you to transfer crypto. **The 2025–2026 wave in France** included home invasions, kidnappings of holders and their relatives, and a Ledger co-founder kidnapped in January 2025.

### Prevention
1. **Don't be known as a holder** (Section 23). Most victims were found through **data leaks** or **public displays**.
2. **Data minimisation:** KYC exposure, tax tools, vendor accounts, delivery addresses.
3. **Home protection:** home-security-in-depth.md (address denial, alarm, safe room).
4. **Make it impossible to comply alone:**
   - **Multisig** with keys in different locations, so you physically can't sign alone.
   - A **professional or trusted key holder** with a **time delay** or verification procedure.
   - The vault **can't be moved quickly**, and attackers can be told that truthfully.
5. **Decoy wallet / Trick PINs** for small believable amounts (Section 12).
6. **Family:** code words, awareness that relatives are targeted too (physical-security.md, Section 20).

### If it happens
- **Your life and your family's lives come first.** Money can be replaced.
- **Comply** with what you can. Don't fight armed attackers over crypto.
- Revealing a decoy is an option, not an obligation. **If in doubt, give them what they want.**
- Afterwards: **police immediately**, then your security contact. Record transaction IDs for tracing. Exchanges and analysis firms can sometimes freeze stolen funds quickly.

---

## 25. Legal and Tax

### Switzerland
- **Holding** crypto is legal, including in self-custody and including privacy coins.
- **Wealth tax:** declare holdings at year-end value (the ESTV publishes year-end rates).
- **Capital gains:** generally **tax-free** for private wealth. **Professional trading** criteria (frequency, leverage, holding period, share of income) can make gains taxable income.
- **Mining, staking, payments for work:** taxable income.
- **Purchases:** regulated providers must identify customers above **CHF 1,000** per day for linked transactions (FINMA). **Travel rule:** transfers between providers carry identity data. Transfers to your own wallet may require **proof of ownership** (for example signing a message).
- **CARF:** in law since 1 January 2026. International exchange delayed to 2027 at the earliest.

### European Union
- **Transfer of Funds Regulation** (travel rule) since 30 December 2024. Transfers above **EUR 1,000** between a provider and a self-hosted wallet require the provider to verify ownership.
- **DAC8:** platforms report customers' crypto transactions to tax authorities from 2026.
- **AMLR:** from 2027, no anonymous accounts and no handling of anonymity-enhancing coins by providers.
- **Germany:** private gains tax-free after a one-year holding period. Under one year: taxable above the annual exemption.

### Everywhere
- **Records:** every acquisition, disposal, transfer between own wallets, fees, income (Form 2). Lawful origin must be provable.
- **Sanctions:** dealing with sanctioned addresses or services is a crime.
- **Privacy tools:** legal status varies and is changing (Section 21).

---

## 26. Lessons From Real Incidents

| Year | Incident | Lesson |
|---|---|---|
| **2020** | A hardware wallet vendor's customer database (names, home addresses, phone numbers) leaked and was published. Customers received threats and phishing. | **Vendor accounts leak. Pickup points, aliases.** |
| **2023** | A hardware wallet vendor's web connection library was compromised in a supply-chain attack, and dApp users were drained. | **Hardware screen verification. No blind signing.** |
| **2025, Feb** | An exchange lost about USD 1.5 billion after signers approved a malicious transaction shown to them through a compromised multisig web interface. | **What the computer shows can lie. Verify on the device. Clear signing only.** |
| **2025, Jan** | A hardware wallet co-founder was kidnapped in France and mutilated for ransom, then rescued. | **Visible wealth and public profile attract violence.** |
| **2025, May** | An exchange disclosed that bribed support staff had stolen customer data (names, addresses, ID images, balances), which was used for impersonation scams. | **KYC data leaks. Treat any "support" contact as hostile.** |
| **2025–2026** | Wave of wrench attacks in France, fed by a leaked tax dossier and a crypto tax-tool breach. | **Every database that links your name to holdings is a risk.** |
| **2025, Nov** | A privacy wallet co-founder sentenced to five years in the US. | **Privacy-tool legal status is shifting. Know the law.** |

---

## 27. Common Mistakes

| Mistake | Consequence |
|---|---|
| Photo of the seed "just as backup" | Cloud sync, stolen funds |
| Seed in a password manager or notes app | One breach, everything gone |
| Hardware wallet bought on a marketplace | Tampered device or pre-filled seed |
| Using a seed card that came pre-filled | Scam: funds stolen |
| Typing the seed into a "validator" website | Instant theft |
| Copying an address from transaction history | Address poisoning |
| Checking only the first and last characters | Poisoned look-alike passes |
| Blind signing | Drained |
| Unlimited token approvals | Drained later |
| No recovery test before funding | Discover the backup is wrong when it's too late |
| Passphrase forgotten or stored with the seed | Total loss, or no protection |
| Seed split into two halves | Weak security |
| Multisig without the descriptor backed up | Hard or impossible recovery |
| Two multisig keys in the same place | One burglary takes both |
| Portfolio screenshots on social media | Target for scams and violence |
| Hardware wallet delivered to home in your name | Address in a leakable database |
| Funds left on an exchange | Hack, freeze, insolvency |
| Flipper or other gadgets as "cold storage" | Untested, wide attack surface |
| Ignoring tax | Legal problems that no privacy tool fixes |
| Buying from unknown sellers without questions | Tainted coins, frozen funds |

---

## 28. Procedures

### A. Set up a hardware wallet (cold tier)
1. Buy direct, delivered to a pickup point (Section 6).
2. Check packaging, run the authenticity check, update firmware.
3. Private room, phone away, no cameras.
4. New wallet on the device. Write the 24 words. Verify them.
5. Long PIN. Strong passphrase. Store the passphrase separately.
6. Create the watch-only wallet in Sparrow (connected to your own node).
7. Recovery drill (Procedure G) with a small amount.
8. Stamp the words on metal. Store backups in two locations (Form 3).
9. Fund in steps.

### B. Set up a 2-of-3 multisig vault
1. Three devices from **three vendors** (for example Coldcard, Trezor, SeedSigner).
2. Initialise each separately (Procedure A, steps 3–5). Each gets its own metal backup.
3. In Sparrow: New wallet, Multisig, 2-of-3. Import each device's xpub (USB, microSD or QR).
4. **Verify the first receive address on every device.**
5. **Export the descriptor.** Back it up with each key location and encrypted digitally.
6. Test: receive a small amount, then spend it with two different keys.
7. Distribute keys to three locations. Record locations in Form 3 (no secrets).
8. Recovery drill annually.

### C. Build a SeedSigner
1. Buy a Pi Zero v1.3 (no WiFi/BT), the 240x240 Waveshare HAT and a compatible camera, from different shops.
2. Download the image from the official repository. **Verify the GPG signature and SHA-256.**
3. Write it to microSD, assemble, boot. Remove the SD card after boot if desired.
4. Generate the seed (dice or camera entropy). Write the words. Optionally make a **SeedQR** and treat it as the seed.
5. Export the xpub by QR to Sparrow (watch-only).
6. Test: sign a small transaction by QR. Power off: the device forgets everything.

### D. Set up your own node
1. Raspberry Pi 5 / mini-PC, 2 TB SSD, wired, UPS.
2. Install Umbrel / Start9 / RaspiBlitz. Let the node sync fully.
3. Install Fulcrum or electrs and a mempool explorer.
4. Point Sparrow and Electrum at your server. Disable public servers.
5. Remote access over Tor only. Admin interfaces never exposed to the internet.

### E. Send a transaction safely
1. Address from a trusted channel, **not from history**.
2. Coin control: select the coins you intend to spend (labels).
3. Build the transaction in Sparrow. Send it to the device (USB/QR/microSD).
4. **On the device:** full address, amount, fee, change address belongs to you.
5. Sign, broadcast through your own node.
6. New recipient or large amount: test transaction first.
7. Label the transaction. Record it for tax (Form 2).

### F. Receive safely
1. New address in the coordinator.
2. **Verify it on the device screen.**
3. Share it through a trusted channel.
4. Label the incoming coins with their source.

### G. Recovery drill
1. Send a small amount to the wallet.
2. **Wipe** a test device (or use a second device of the same type).
3. Restore from the metal backup + passphrase.
4. Check that the restored wallet shows the same first address and the test funds.
5. Spend the test funds back.
6. Record date and result in Form 3. **Never skip this before funding.**

### H. Seed or passphrase may be compromised
1. **Act immediately.** Assume the attacker is moving now.
2. Initialise a **new** wallet on a clean device (Procedure A).
3. **Sweep** all funds to the new wallet, at a priority fee.
4. Retire the old seed: destroy its backups (P-5+, metal physically destroyed).
5. Investigate how it happened. Fix the cause before continuing.

### I. Coercion
1. **Survive.** Comply. Protect people, not coins.
2. Afterwards: police immediately. Record transaction IDs and addresses.
3. Notify exchanges and analysis firms if funds may pass through them.
4. Review everything: how did they find you (Section 23)?

### J. Move from exchange to self-custody
1. Set up the cold wallet (Procedure A).
2. Add the receiving address to the exchange withdrawal allowlist (verify it on the device).
3. Test withdrawal with a small amount. Confirm receipt.
4. Withdraw the rest. Keep only active trading funds on the exchange.
5. Label the coins "exchange - identified" and keep them separate (Section 20).

---

## 29. Maintenance Schedule

| Interval | Task |
|---|---|
| **Per transaction** | Device-screen verification, labels, record keeping |
| **Monthly** | Firmware and software updates (official sources, check announcements). EVM approvals review. Node health check. |
| **Quarterly** | Social media and data-broker exposure check. Exchange balances moved down the tiers. |
| **Annually** | **Recovery drill** for every wallet. Metal backups inspected. Inheritance letter updated. Tax records complete. Multisig key locations checked. Discontinued devices migrated. |
| **On event** | Move house: backup locations re-checked. Relationship change: inheritance and knowledge reviewed. Suspected compromise: Procedure H. |

---

## 30. Forms

**No seeds, passphrases, PINs or SeedQRs on any form.** Forms are CONFIDENTIAL (they reveal what exists and where).

### Form 1: Wallet Inventory

```text
WALLET INVENTORY                                     Updated ________
------------------------------------------------------------------------------
Wallet label | Tier (hot/cold/vault) | Type (single/multisig) | Device(s) + vendor | Passphrase used Y/N | Coordinator | Descriptor backed up Y/N
-------------|------------------------|------------------------|--------------------|---------------------|-------------|------------------------
             |                        |                        |                    |                     |             |
```

### Form 2: Acquisition and Disposal Record (tax)

```text
TRANSACTION RECORD - Year ____
------------------------------------------------------------------------------
Date | Type (buy/sell/income/transfer own) | Asset | Amount | Price (CHF) | Fee | Counterparty type | Method | Wallet label | TxID (short)
-----|-------------------------------------|-------|--------|-------------|-----|-------------------|--------|--------------|-------------
     |                                     |       |        |             |     |                   |        |              |
Year-end holdings (for wealth tax): Asset | Amount | ESTV rate | CHF value
```

### Form 3: Backup Location and Drill Register

```text
BACKUP REGISTER (locations only - NO SECRETS)
------------------------------------------------------------------------------
Wallet label | Item (seed metal / passphrase copy / descriptor / device) | Location code | Last inspected | Condition
-------------|------------------------------------------------------------|---------------|----------------|----------
             |                                                            |               |                |
Location codes are defined in a separate key kept by: ____________
------------------------------------------------------------------------------
RECOVERY DRILLS
Date | Wallet label | Device used | Result (OK / problem) | Action taken | Initials
```

### Form 4: Letter of Instruction (template, no secrets)

```text
LETTER OF INSTRUCTION - CRYPTO ASSETS              Date ________
------------------------------------------------------------------------------
1. Assets exist in these forms: [e.g., Bitcoin in a 2-of-3 multisig; small hot wallet]
2. Devices and backups are kept at: [location codes / general descriptions only]
3. Software needed for recovery: [e.g., Sparrow Wallet, from official site only]
4. Recovery works like this (in principle): [two of three keys + wallet descriptor]
5. Contact for technical help: [name, phone]
6. Lawyer / executor: [name, phone]
7. Collaborative custody service (if any): [name, contact]
8. WARNING: Anyone asking for the seed words online is a scammer.
   Never type seed words into a website or app.
Signed ____________   Next review ________
```

---

## 31. Resources

| Resource | Use |
|---|---|
| Manufacturer sites (trezor.io, ledger.com, coinkite.com, bitbox.swiss, blockstream.com, foundation.xyz, keyst.one) | Buy direct, firmware, authenticity checks |
| **seedsigner.com** / official GitHub | SeedSigner images, build guides, verification |
| **sparrowwallet.com** | Coordinator, coin control, multisig |
| **electrum.org** | Desktop wallet (also in Tails) |
| **umbrel.com**, **start9.com**, **raspiblitz.org** | Node platforms |
| **mempool.space** (self-host) | Explorer, fee estimation |
| **bisq.network**, **learn.robosats.com**, **peachbitcoin.com**, **hodlhodl.com** | P2P marketplaces (read terms and local law) |
| **revoke.cash** | Review and revoke EVM approvals |
| **getmonero.org**, **featherwallet.org** | Monero wallets |
| **ESTV** (estv.admin.ch) | Swiss year-end crypto rates, tax guidance |
| **FINMA** (finma.ch) | Swiss regulation |
| **BIP39 word list** (official Bitcoin repository) | Spelling check, offline |

---

## 32. Pocket Card

```text
CRYPTO SELF-CUSTODY - POCKET CARD

SEED: never digital. No photo, cloud, notes, password manager. Metal, two locations.
NO ONE needs your seed. "Support", "validators", "airdrops" asking = scam.
PASSPHRASE: strong, exact, stored SEPARATELY. Lose it = lose funds.

BUY: direct from maker, to a pickup point, email alias. Pre-filled seed card = scam.
INIT: offline, alone, no cameras. Device makes the seed. Drill before funding.

SEND: address from trusted channel, NOT history. Verify FULL address ON DEVICE.
      Test first for new recipients. Never blind-sign. Revoke old approvals.

TIERS: exchange -> hot (small) -> cold (HW + passphrase) -> vault (2-of-3, 3 vendors, 3 places).
DIY: SeedSigner on Pi Zero v1.3 = real. Flipper Zero = experiment only, test funds.
PRIVACY: own node + Tor. New address every time. Coin control. Don't merge sources.
         Never share xpub. Never post holdings.

NO-KYC = less data, not no tax. Keep records. No structuring. Know your counterparty.
COERCION: life first. Multisig so you CAN'T comply alone. Decoy wallet. Police after.
```

---

# ANNEXES

## Annex A: Device Settings Reference

Labels change between firmware and app versions. If a label differs, look for the closest match. **Never change a setting in a "danger" area unless you understand it, and never during a transaction.**

### A1. Trezor (Trezor Suite, desktop)

**Application tab**

| Setting | Recommendation | Why |
|---|---|---|
| **Labeling** | On, with neutral labels | Coin labels help coin control and tax records. Never label with names or amounts. |
| **Auto eject wallets** | **On** | Wallet data disappears from the screen when the device is disconnected |
| **Store device related data** | **Off** on any shared computer; optional on a dedicated one | Leaves less on the computer |
| **Biometric authentication** | Off | The computer unlock shouldn't unlock your wallet view |
| **Tor** | On if you don't use your own node | Hides your IP from Trezor's servers |
| **Address display** | Spaced (4-character groups) | Easier full-address comparison |
| **Anonymous data collection** | **Off** | Less telemetry |
| **Automatic updates** | Off; update manually after checking the changelog | You decide when software changes |
| **Start Trezor Suite automatically / tray icon** | Off | Less background exposure |
| **Early Access / Experimental features** | **Off** | Unreleased code |

**Device tab**

| Setting | Recommendation | Why |
|---|---|---|
| **Check wallet backup** | Run after setup and **annually** | Simulated recovery confirms the words are correct |
| **Create Multi-share Backup** | Optional (Section 13) | Splits the backup into shares (Shamir) |
| **Use passphrase wallets** | **On** for the cold tier | Enables the passphrase (Section 12) |
| **Firmware type** | **Bitcoin-only** if you only hold Bitcoin | Smaller code base. **Changing it wipes the device**, so decide before setup. |
| **PIN** | On, long (8+ digits) | Basic device protection |
| **Safety checks** | **Strict** (default) | Blocks risky actions such as mismatched keys or absurd fees |
| **Check device** (Safe models) | Run on arrival and after any doubt | Authenticity check |
| **Device name** | Neutral ("Device 2") | Never "BTC Savings" or your name |
| **Homescreen** | Default or neutral | Nothing that reveals the owner |
| **Auto-lock time** | Short (1–5 minutes) | Unattended device locks quickly |
| **Auto connect** | Off | Apps must ask each time |
| **Manage Bluetooth pairing** (Safe 7) | Remove every pairing you don't actively use | Smaller wireless attack surface |
| **Set up wipe code** | **On** for high-risk holders | A second PIN that wipes the device. Only with a tested backup. |
| **Turn off device check / firmware authenticity check** | **Never** | These detect counterfeit devices and firmware |
| **Install custom firmware** | Never, for real funds | Unverified code |

**Networks tab**
- **Custom backends:** point Bitcoin at **your own Electrum server** (Annex B2). Then Trezor's servers no longer see your addresses.

**Connected apps tab**
- Revoke every **"Always allow"** permission you don't actively use. Disconnect stale WalletConnect sessions.

**On the device itself**
- Confirm every address and amount **on the device screen**.
- If "Use passphrase wallets" is on, enter the passphrase **on the device**, not on the computer, when the device offers that option.

### A2. Ledger (Ledger Wallet app and device)

**Ledger Wallet app (formerly Ledger Live)**

| Setting | Recommendation | Why |
|---|---|---|
| **Password lock** | **On** | Stops anyone at the computer from viewing balances |
| **Analytics / share usage data** | **Off** | Less telemetry |
| **Personalised recommendations** | **Off** | Less profiling |
| **Experimental features / developer mode** | **Off** | Unreleased features, extra app types |
| **Hide empty token accounts** | On | Hides airdropped junk tokens that are often bait |
| **Genuine check** ("My Ledger") | Run on first connection and after doubt | Authenticity check |

**Device settings**

| Setting | Recommendation | Why |
|---|---|---|
| **PIN** | 8 digits, not a date | **Three wrong attempts reset the device.** Have your backup ready. |
| **Auto-lock / PIN lock** | Short | Unattended device locks |
| **Passphrase** | **On** for the cold tier | Two modes, below |
| **Bluetooth** (Nano X, Stax, Flex, Gen5) | **Off** if you use USB | Smaller wireless attack surface |
| **NFC** (models with NFC) | Off unless needed | Same reason |
| **Ledger Recover** | **Don't subscribe** for this manual's goals | Seed shares held by custodians after ID verification |

**Ledger passphrase modes**

| Mode | How it works | Use |
|---|---|---|
| **Temporary passphrase** | You type the passphrase on the device each session. After power-off, the device returns to the standard wallet. | Strongest. Nothing stored for the passphrase wallet. |
| **Passphrase attached to a secondary PIN** | The device stores the passphrase. One PIN opens the standard wallet, a second PIN opens the passphrase wallet. | Convenient. Also works as a **decoy setup**: under pressure, the main PIN shows the small wallet. |

- Up to **100 characters**, case-sensitive. **Enter it only on the device.**
- Ledger doesn't store a temporary passphrase anywhere. **Forget it and that wallet is gone.**

**Ethereum app (and similar apps) settings**

| Setting | Recommendation |
|---|---|
| **Blind signing** | **Off.** If a transaction can't be shown in readable form, reject it. |
| **Debug data** | Off |
| **Nonce display** | Optional (useful for advanced verification) |

### A3. Coldcard (Mk4 and Q)

**First steps**
1. **Anti-phishing words:** when you enter the first part of your PIN, Coldcard shows two words. **Write them down. If they're ever different, stop: don't enter the rest of the PIN.** The device may have been swapped. Restore your backup on a new Coldcard.
2. **Main PIN:** a prefix and a suffix. Long. **There's no reset for a forgotten Main PIN.** After **13 wrong attempts the device bricks itself** permanently.

**Hardware on/off settings (for air-gapped use)**

| Setting | Recommendation |
|---|---|
| **USB port** | **Off** (power only). Use microSD or QR (Q) for data. |
| **Virtual disk** | Off unless you use it |
| **NFC** | **Off** unless you use it |

**Trick PINs** (Settings, Login Settings, Trick PINs)

| Action | What it does | Use |
|---|---|---|
| **Duress Wallet** | Opens a separate wallet (BIP-85 derived recommended) as if it were the main one | Decoy under coercion. Fund it with a believable small amount. |
| **Wipe Seed: Wipe & Reboot** | Wipes and reboots without notice | Emergency destruction |
| **Wipe Seed: Silent Wipe** | Wipes silently. The device acts as if the PIN was wrong. | Destruction without revealing it |
| **Wipe Seed: Wipe -> Wallet** | Wipes silently, then opens a duress wallet | Destruction plus decoy |
| **Wipe Seed: Say Wiped, Stop** | Wipes and says so | Visible destruction |
| **Brick Self** | Device permanently unusable, shows "Bricked" | Final option |
| **Login Countdown** (Wipe & Countdown / Countdown & Brick / Just Countdown) | A delay from 5 minutes up to 28 days, optionally wiping or bricking | Makes "sign now" impossible |
| **Look Blank** | Looks wiped but isn't | Hides that a wallet exists |
| **Just Reboot** | Reboots, nothing else | Harmless decoy |
| **Delta Mode** | Opens the main wallet but produces invalid signatures. Some actions wipe. Must match the Main PIN except the last four digits. | **Advanced only.** The manufacturer warns it's not for novices. |

**Wrong-PIN actions** ("Add If Wrong"): wipe, silent wipe, brick, last chance, reboot. Choose deliberately.

**Rules for Trick PINs**
- [ ] **Tested backup first.** Every wipe or brick option destroys the device's copy of the seed.
- [ ] **Write down which PIN does what**, separately from the PINs themselves, and keep it with the backup register (Form 3), in coded form.
- [ ] Practise the duress flow with test amounts.

**Other Coldcard settings**

| Setting | Recommendation |
|---|---|
| **Passphrase** (main menu) | Use it for the cold tier. Enter it on the device. |
| **Backup** (Advanced/Tools) | Encrypted backup to microSD. The device shows a **12-word password** for it. Store that like a seed. |
| **Nickname** | Neutral or none |
| **Scramble keys** | On, if you enter PINs where someone could watch |

### A4. BitBox02 (BitBoxApp)

| Setting | Recommendation | Why |
|---|---|---|
| **Device name** | Neutral | No owner or purpose hints |
| **Passphrase** (optional passphrase) | **On** for the cold tier | Section 12. Entered on the device. |
| **microSD backup** | Optional, as a second backup alongside the written words. Store the card like a seed. | Convenience and redundancy |
| **Show / check recovery words** | Check after setup and annually | Verifies the backup |
| **Enable Tor proxy** (Advanced settings) | On if you don't use your own node. Needs Tor running on the computer (the app connects through it). | Hides your IP from BitBox servers |
| **Connect your own full node** | **On** (Annex B2) | Your addresses stay with you |
| **Bitcoin-only edition** | If you only hold Bitcoin | Smaller code base |
| **Factory reset** | Only with a tested backup | Wipes the device |

### A5. Sparrow Wallet (coordinator)

**Preferences, General**

| Setting | Recommendation |
|---|---|
| **Bitcoin unit** | Your choice |
| **Fee rates source** | Your own mempool (Annex B2), or default |
| **Currency / exchange rate source** | **None** if you don't need fiat values (fewer outside requests) |
| **Check for updates** | On, but verify every download (Tools, Verify Download) |

**Preferences, Server**

| Option | Use |
|---|---|
| **Public server** | Testing only. The server sees your addresses. |
| **Bitcoin Core** | Connect directly to your own Bitcoin Core node |
| **Private Electrum** | **Recommended:** your own Fulcrum or electrs server (Annex B2). Use **Test Connection**. |
| **Use proxy** | Only if you route through Tor or another proxy you control |

**Wallet tabs**

| Tab | Use |
|---|---|
| **Settings** | Policy (single or multisig), script type (native SegWit or Taproot), keystores (connected hardware, airgapped, xpub). **Export the output descriptor** here (File, Export) and back it up. |
| **Receive** | New address each time. **Display Address** on the hardware device to verify it. |
| **Send** | Build transactions. Coin control via the UTXOs tab. |
| **UTXOs** | Select coins to spend. **Freeze** coins you never want spent automatically (dust, unknown origin). |
| **Addresses / Transactions** | Labels for every entry. Labels export as a standard file for records. |

**Tools**

| Tool | Use |
|---|---|
| **Verify Download** | Checks signatures of downloaded wallet software |
| **Sign/Verify Message** | Prove ownership of an address (often required by Swiss providers for withdrawals to your own wallet) |
| **Show PSBT / Load Transaction** | Air-gapped signing via QR or file |
| **Restart in Testnet** | Practise without real funds |

---

## Annex B: DIY Builds

### B1. SeedSigner, full build

**Parts**

| Part | Detail |
|---|---|
| Raspberry Pi Zero **v1.3** | No WiFi, no Bluetooth. Usually sold **without header pins**. |
| GPIO header | Solder it on, or use a press-fit (hammer) header |
| Waveshare 1.3" LCD HAT | **240x240 version only.** Similar-looking boards are incompatible. |
| Camera | Pi Zero-compatible (OV5647-sensor modules are tested), with a **Zero-size ribbon cable** |
| microSD card | Small capacity is enough. Use a new card. |
| Power | Micro-USB power bank or wall adapter into the **PWR** port (not the data port) |
| Case | Open-source printable enclosures exist, or buy a case kit |

Buy parts from **different shops**. Nobody needs to see the whole device.

**Software verification [MUST]** (on your normal computer, Linux/macOS terminal)
1. From the **official SeedSigner GitHub releases page**, download:
   - the image file for your Pi model
   - the **SHA-256 manifest** (`seedsigner.<version>.sha256.txt`)
   - the **signature** for the manifest (`.sig`)
2. Import the SeedSigner signing key from the project's published source, and check its fingerprint against a second source.
3. Verify the signature:
   `gpg --verify seedsigner.<version>.sha256.txt.sig`
   Look for **"Good signature"**. Ignore the "not certified" warning only if the fingerprint matches what you checked.
4. Verify the image hash:
   `shasum -a 256 --check --ignore-missing seedsigner.<version>.sha256.txt`
   Look for **OK** next to the image name.
5. Write the image to the microSD with Raspberry Pi Imager ("Use custom") or Balena Etcher.

**Assembly**
1. Header pins on the Pi Zero (solder or press-fit).
2. Camera ribbon into the Pi's camera connector (contacts facing the board).
3. LCD HAT onto the header pins.
4. microSD in. Case closed.
5. Power to the PWR port. Boot takes under a minute.

**Settings** (menu varies by version)

| Setting | Recommendation |
|---|---|
| **Persistent settings** | Off (nothing written to the SD card) unless you want settings remembered |
| **Coordinator software** | Sparrow (or the one you use) |
| **Denomination display** | Your choice |
| **Network** | Mainnet (Testnet for practice) |
| **Script types** | Native SegWit and/or Taproot to match your coordinator |
| **Sig types** | Single-sig and multisig as needed |
| **BIP-39 passphrase** | Enable if you use a passphrase |
| **Compact SeedQR** | On if you use SeedQR (smaller QR) |
| **Privacy / dire warnings** | **Keep on** |
| **Camera rotation** | Adjust to your case |

**Creating a seed**
- **Dice:** **99 rolls for 24 words** (50 for 12). Use casino-grade dice, roll in private. Best entropy you control.
- **Camera:** an image of a random scene as entropy. Convenient but less transparent.
- **Calculate final word:** if you generated words yourself (for example with coin flips and the BIP39 list), SeedSigner can calculate the valid last word.
- Write the words. **Optional SeedQR:** transcribe the displayed QR onto a SeedQR template by hand. **The SeedQR is your seed.** Store it like the words.

**Connecting to Sparrow**
1. SeedSigner: load the seed, then **Export Xpub**, choose single-sig or multisig, the script type and the coordinator. An animated QR appears.
2. Sparrow: File, New Wallet, Airgapped Hardware Wallet, **SeedSigner**, scan.
3. **Verify:** scan Sparrow's first receive address QR with SeedSigner (address verification). It must confirm it belongs to the seed.

**Signing a transaction**
1. Sparrow: build the transaction, then **Show QR** (animated PSBT).
2. SeedSigner: Scan, then **review recipient, amount, fee and change** on its screen.
3. Approve. SeedSigner shows the signed QR.
4. Sparrow: **Scan QR**, then Broadcast.
5. Power off SeedSigner. The seed is gone from the device.

### B2. Raspberry Pi node (umbrelOS)

**Hardware**

| Part | Detail |
|---|---|
| **Raspberry Pi 5** (recommended; Pi 4 works but needs a bootloader update) | 8 GB RAM recommended for a Bitcoin node with an Electrum server |
| **Official Raspberry Pi power supply** | Third-party supplies cause instability |
| Active cooler | Sustained load during sync |
| **microSD, 32 GB or more** | Holds umbrelOS |
| **SSD, 2 TB** (USB 3 or NVMe via HAT) | The blockchain is far beyond 500 GB. 2 TB leaves room. |
| Ethernet cable | Wired to the router. No WiFi. |
| Small UPS | Protects against corruption during power cuts |

**Install**
1. Pi 4 only: update the bootloader first.
2. Download the **umbrelOS Raspberry Pi image** from the official site. Flash it to the microSD with Raspberry Pi Imager or Balena Etcher.
3. Insert the card. **Leave USB drives unplugged for first boot.** Connect ethernet and power.
4. After a few minutes, open `umbrel.local` from a computer on the same network. Create the account: **long unique password**, and turn on **two-factor authentication** in the settings.
5. Connect the SSD and add it as storage.
6. Install apps:
   - **Bitcoin Node** (wait for full sync: often days on a Pi)
   - **Electrs** or **Fulcrum** (Electrum server)
   - **Mempool** (your own explorer and fee estimates)
7. Connect Sparrow: Preferences, Server, **Private Electrum**, the address and port shown in the Electrs/Fulcrum app. **Test Connection.**
8. Point Trezor Suite (Custom backends) and BitBoxApp (own full node) at the same server.

**Hardening**
- [ ] Node on its own network segment (home-security-in-depth.md, Section 27).
- [ ] **No port forwarding on the router.** Admin pages never reachable from the internet.
- [ ] Remote access only through a VPN you control.
- [ ] Updates applied after reading release notes.
- [ ] Physical: the Pi sits in a locked cabinet with the router.

**Alternative:** **RaspiBlitz** (Pi 4/5), more manual and more configurable.

### B3. Electrum offline signing with Tails

A DIY air-gapped signer using two computers and Electrum, which is included in Tails.

| Machine | Role |
|---|---|
| **Offline** | Dedicated laptop, **WiFi/Bluetooth removed or disabled in hardware**, booting **Tails in Offline Mode**. Holds the private keys only during the session. |
| **Online** | Your normal coordinator computer with a **watch-only** wallet |

**Setup**
1. Offline machine: Tails, **Offline Mode** on (Welcome Screen, Additional Settings). Open Electrum, create a **standard wallet** with a **new seed**. Write the words. Optionally add a passphrase.
2. Wallet, Information: copy the **master public key** (xpub) onto a USB stick used only for this.
3. Online machine: Electrum, new wallet, "Use a master key", paste the xpub. This is **watch-only**: it can see and build transactions but can't sign.
4. Shut down Tails. Nothing persists unless you saved the wallet to Persistent Storage. **Recommended: don't.** Restore from the seed each session (stateless, like SeedSigner).

**Signing**
1. Online: build the transaction, choose **Preview**, then export it to file (or QR).
2. Move the file to the offline machine by USB.
3. Offline (Tails, Offline Mode): restore the wallet from seed, **Tools, Load transaction, From file**. Check recipient, amount, fee. **Sign**. Export the signed transaction to the USB.
4. Online: load the signed transaction, **Broadcast**.
5. Shut down Tails. Memory is wiped.

**Caveats**
- Typing a seed into a computer is riskier than into a hardware wallet: firmware or hardware keyloggers are possible. **Use a dedicated offline laptop**, and prefer a hardware wallet or SeedSigner for large amounts.
- The USB stick is the bridge. Dedicate it, and never use it on other machines.

### B4. Flipper Zero test setup (experiment only)

Section 9 explains why this isn't for real funds. If you want to learn with it:

1. Use a **dedicated SD card** in the Flipper, with no other apps installed.
2. Install **FlipBIP** from the official Flipper app catalogue or the author's repository.
3. Settings: choose **Enclave** encryption (the key stays in the Flipper's secure enclave).
4. Generate a **24-word** seed. Write it down. Set a **BIP39 passphrase** and store it separately.
5. Note the first receive address. **Check it against a second wallet** (for example Sparrow on Testnet with the same seed, or a watch-only check) to confirm the derivation.
6. Send only a **test amount**. Practise recovering it into a proper wallet (Section 28, Procedure G).
7. When finished, move the funds out and wipe the app data.

---

<div align="center">

**Author / Gresa Hisa**

</div>
