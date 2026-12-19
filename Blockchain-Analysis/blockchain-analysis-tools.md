# Blockchain Analysis Tools & Scanners

A categorized reference of block explorers, on-chain intelligence, forensics, transaction debuggers, token/scam scanners, smart-contract security tools, and data sources.

**Legend:** `Free` · `Freemium` (free tier + paid) · `Paid` (enterprise/sales-led) · `OSS` (open source, self-run)

> Status checked November 2026. This space moves fast — tools get acquired, rebranded, or shut down. See [Defunct / Unmaintained](#13-defunct--unmaintained) before relying on older guides.

---

## Contents

1. [Multi-Chain Explorers](#1-multi-chain-explorers)
2. [Chain-Specific Explorers](#2-chain-specific-explorers)
3. [Cross-Chain & Bridge Explorers](#3-cross-chain--bridge-explorers)
4. [Fund Tracing & Wallet Intelligence (Free / Freemium)](#4-fund-tracing--wallet-intelligence-free--freemium)
5. [Enterprise Forensics & Compliance](#5-enterprise-forensics--compliance)
6. [Transaction Debuggers, Decoders & Decompilers](#6-transaction-debuggers-decoders--decompilers)
7. [Token, Rug-Pull & Honeypot Scanners](#7-token-rug-pull--honeypot-scanners)
8. [Wallet Security & Approval Scanners](#8-wallet-security--approval-scanners)
9. [Threat Intel, Scam & Hack Databases](#9-threat-intel-scam--hack-databases)
10. [Smart Contract Security Scanners](#10-smart-contract-security-scanners)
11. [Market, DeFi & On-Chain Analytics](#11-market-defi--on-chain-analytics)
12. [MEV & Mempool](#12-mev--mempool)
13. [Defunct / Unmaintained](#13-defunct--unmaintained)
14. [Data APIs, Nodes & Self-Hosted Pipelines](#14-data-apis-nodes--self-hosted-pipelines)
15. [Identity / OSINT Helpers](#15-identity--osint-helpers)
16. [Learning, CTFs & Bug Bounties](#16-learning-ctfs--bug-bounties)
17. [Investigation Starter Stack](#17-investigation-starter-stack)

---

## 1. Multi-Chain Explorers

| Tool | Pricing | Coverage | Use it for |
|---|---|---|---|
| [Blockchair](https://blockchair.com) | Freemium | ~40+ chains incl. BTC, ETH, LTC, DOGE, XMR | Advanced filters, privacy-o-meter, bulk dumps, API |
| [OKLink](https://www.oklink.com) | Freemium | Very broad (L1s + L2s) | Explorer + address labels + basic tracing |
| [Blockscan](https://blockscan.com) | Free | Etherscan-family chains | Search one address across all Etherscan explorers |
| [3xpl](https://3xpl.com) | Freemium | Many chains | Fast, clean multi-chain lookup + API |
| [Blockscout](https://blockscout.com) | Free / OSS | Hundreds of EVM chains | Open-source explorer; self-hostable |

## 2. Chain-Specific Explorers

### Bitcoin & UTXO chains
| Tool | Pricing | Notes |
|---|---|---|
| [mempool.space](https://mempool.space) | Free / OSS | Best BTC explorer: mempool viz, fee estimates, Lightning, self-hostable, Tor |
| [Blockstream Explorer](https://blockstream.info) | Free / OSS | Esplora-based, Liquid support, Tor |
| [Blockchain.com Explorer](https://www.blockchain.com/explorer) | Free | Oldest BTC explorer |
| [Bitaps](https://bitaps.com) | Free | Lightweight BTC explorer + fee stats |
| [BTC RPC Explorer](https://github.com/janoside/btc-rpc-explorer) | OSS | Self-hosted on your own node (max privacy) |
| [Litecoin Space](https://litecoinspace.org) | Free / OSS | mempool.space fork for LTC |

### Ethereum & EVM L1/L2s
| Tool | Chain | Notes |
|---|---|---|
| [Etherscan](https://etherscan.io) | Ethereum | Labels, verified source, token approvals, API V2 (multichain) |
| [Ethplorer](https://ethplorer.io) | Ethereum | Token-focused view |
| [beaconcha.in](https://beaconcha.in) | Ethereum consensus | Validators, staking, slashing |
| [Otterscan](https://github.com/otterscan/otterscan) | Ethereum (self-hosted) | Local explorer on Erigon/Reth — no third-party leakage |
| [BscScan](https://bscscan.com) | BNB Chain | Etherscan family |
| [PolygonScan](https://polygonscan.com) | Polygon PoS | Etherscan family |
| [Arbiscan](https://arbiscan.io) | Arbitrum | Etherscan family |
| [Optimistic Etherscan](https://optimistic.etherscan.io) | Optimism | Etherscan family |
| [BaseScan](https://basescan.org) | Base | Etherscan family |
| [Lineascan](https://lineascan.build) | Linea | Etherscan family |
| [Scrollscan](https://scrollscan.com) | Scroll | Etherscan family |
| [zkSync Explorer](https://explorer.zksync.io) | zkSync Era | Official |
| [Voyager](https://voyager.online) | Starknet | Starknet explorer |
| [Snowtrace](https://snowtrace.io) | Avalanche C-Chain | |
| [Hypurrscan](https://hypurrscan.io) | Hyperliquid | Perps/HyperEVM activity |

### Non-EVM
| Tool | Chain | Notes |
|---|---|---|
| [Solscan](https://solscan.io) | Solana | Most used SOL explorer, token/DeFi views |
| [Solana Explorer](https://explorer.solana.com) | Solana | Official |
| [SolanaFM](https://solana.fm) | Solana | Human-readable tx decoding |
| [Tronscan](https://tronscan.org) | Tron | Important for USDT-TRC20 tracing (scams use it heavily) |
| [Tonviewer](https://tonviewer.com) / [Tonscan](https://tonscan.org) | TON | |
| [XRPScan](https://xrpscan.com) / [Bithomp](https://bithomp.com) | XRP Ledger | |
| [Cardanoscan](https://cardanoscan.io) | Cardano | |
| [Mintscan](https://www.mintscan.io) | Cosmos ecosystem | |
| [Subscan](https://www.subscan.io) | Polkadot / Substrate | |
| [Suiscan](https://suiscan.xyz) / [SuiVision](https://suivision.xyz) | Sui | |
| [Aptos Explorer](https://explorer.aptoslabs.com) | Aptos | |
| [NearBlocks](https://nearblocks.io) | NEAR | |
| [TzKT](https://tzkt.io) | Tezos | |
| [xmrchain.net](https://xmrchain.net) | Monero | Tx lookup only — Monero hides amounts/addresses, tracing is very limited |

## 3. Cross-Chain & Bridge Explorers

Essential when funds hop chains (very common in hacks and laundering).

| Tool | Pricing | Bridge / protocol |
|---|---|---|
| [LayerZero Scan](https://layerzeroscan.com) | Free | LayerZero messages (Stargate etc.) |
| [Wormholescan](https://wormholescan.io) | Free | Wormhole / Portal |
| [Axelarscan](https://axelarscan.io) | Free | Axelar / Squid |
| [Socketscan](https://socketscan.io) | Free | Socket / Bungee aggregated bridging |
| [MetaSleuth](https://metasleuth.io) | Freemium | Cross-chain fund-flow graphing (see §4) |

## 4. Fund Tracing & Wallet Intelligence (Free / Freemium)

| Tool | Pricing | Chains | Use it for |
|---|---|---|---|
| [Arkham Intelligence](https://arkm.com) | Freemium | Major L1/L2s | Entity labels, visualizer graphs, alerts, Intel Exchange bounties |
| [Breadcrumbs](https://www.breadcrumbs.app) | Freemium | BTC, ETH, EVM, Tron, more | Visual fund-tracing graphs, case files, risk scores |
| [MetaSleuth](https://metasleuth.io) (BlockSec) | Freemium | 20+ chains | Auto fund-flow tracing, cross-chain, shareable graphs |
| [MistTrack](https://misttrack.io) (SlowMist) | Freemium | BTC, ETH, Tron, EVM | AML risk scoring, address labels, hack tracking |
| [Bubblemaps](https://bubblemaps.io) | Freemium | EVM, Solana, more | Token-holder clustering — spot insider/cabal wallets |
| [Nansen](https://www.nansen.ai) | Freemium | Many | "Smart money" labels, wallet profiler, flows |
| [Cielo](https://app.cielo.finance) | Freemium | EVM + Solana | Wallet tracking & alerts |
| [DeBank](https://debank.com) | Free | EVM | Full DeFi portfolio of any address |
| [Zapper](https://zapper.xyz) | Free | EVM | Portfolio + human-readable activity feed |
| [Whale Alert](https://whale-alert.io) | Freemium | Many | Large-transfer alerts |
| [Bitquery Explorer](https://explorer.bitquery.io) | Freemium | 40+ chains | Coinpath money-flow queries |

## 5. Enterprise Forensics & Compliance

Sales-led, used by exchanges, banks, law enforcement. Mostly not accessible to individuals.

| Tool | Main products | Notes |
|---|---|---|
| [Chainalysis](https://www.chainalysis.com) | Reactor (investigations), KYT (monitoring) | Industry standard; court-tested data |
| [TRM Labs](https://www.trmlabs.com) | Forensics, Transaction Monitoring, Wallet Screening | Strong cross-chain coverage; also runs Chainabuse |
| [Elliptic](https://www.elliptic.co) | Investigator, Lens, Navigator | Screening + investigations |
| [Crystal Intelligence](https://crystalintelligence.com) | Crystal Expert | Formerly Crystal Blockchain |
| [Merkle Science](https://www.merklescience.com) | Tracker, Compass | Risk monitoring + investigations |
| [Global Ledger](https://globalledger.io) | Investigations & AML | Has a free tier |
| [QLUE / BIG](https://blockchaingroup.io) | QLUE, BitRank | Law-enforcement focused |
| [AnChain.AI](https://www.anchain.ai) | Investigation & screening | AI-driven |
| [Scorechain](https://www.scorechain.com) | AML compliance | EU-based |
| [Allium](https://www.allium.so) | Blockchain data & intelligence | Data-platform approach |
| [Inca Digital](https://inca.digital) | Market & on-chain intelligence | Public-sector focus |
| [Nominis](https://www.nominis.io) | Investigations + dark-web intel | |

## 6. Transaction Debuggers, Decoders & Decompilers

Core for incident response / exploit analysis.

| Tool | Pricing | Use it for |
|---|---|---|
| [Phalcon Explorer](https://app.blocksec.com/explorer) (BlockSec) | Free | Exploit tx breakdown: invocation flow, balance changes, fund flow |
| [Tenderly](https://tenderly.co) | Freemium | Tx debugger, simulation, state diffs, alerts |
| [OpenChain](https://openchain.xyz) | Free | Tx tracer + function/event signature database |
| [EthTx](https://ethtx.info) | Free | Decoded Ethereum transactions |
| [Sentio](https://sentio.xyz) | Freemium | Debugger, tracing, monitoring |
| [Dedaub](https://app.dedaub.com) | Freemium | Decompiler for unverified contracts + security suite |
| [Heimdall-rs](https://github.com/Jon-Becker/heimdall-rs) | OSS | EVM decompiler/disassembler/decoder CLI |
| [Foundry `cast`](https://getfoundry.sh) | OSS | CLI: `cast run <tx>` traces, decode calldata, query state |
| [4byte Directory](https://www.4byte.directory) | Free | Function selector → signature lookup |
| [evm.codes](https://www.evm.codes) | Free | Opcode reference + EVM playground |

## 7. Token, Rug-Pull & Honeypot Scanners

| Tool | Pricing | Chains | Checks |
|---|---|---|---|
| [Token Sniffer](https://tokensniffer.com) | Free | EVM | Similar-contract detection, scam score |
| [Honeypot.is](https://honeypot.is) | Free | EVM | Simulates buy/sell — detects can't-sell honeypots & hidden taxes |
| [GoPlus Security](https://gopluslabs.io) | Free / API | Many | Token/address/NFT/approval security API (widely embedded) |
| [De.Fi Scanner](https://de.fi/scanner) | Free | EVM + others | Contract risk flags, admin privileges |
| [RugCheck](https://rugcheck.xyz) | Free | Solana | Mint/freeze authority, LP lock, holder concentration |
| [Solsniffer](https://solsniffer.com) | Free | Solana | Token risk score |
| [CertiK Skynet](https://skynet.certik.com) | Free | Many | Project security scores, audit status, token scan |
| [Webacy](https://www.webacy.com) | Freemium | Many | Wallet + token risk scoring |
| [Bubblemaps](https://bubblemaps.io) | Freemium | Many | Holder clustering (supply concentration red flags) |
| [DexScreener](https://dexscreener.com) | Free | Many | New pairs, liquidity, charts |
| [DEXTools](https://www.dextools.io) | Freemium | Many | Pair explorer, audit flags |
| [GeckoTerminal](https://www.geckoterminal.com) | Free | Many | DEX pools & pricing |
| [Birdeye](https://birdeye.so) | Freemium | Solana + EVM | Token analytics, trader data |

## 8. Wallet Security & Approval Scanners

| Tool | Pricing | Use it for |
|---|---|---|
| [Revoke.cash](https://revoke.cash) | Free / OSS | View & revoke token/NFT approvals across 100+ chains |
| [Etherscan Token Approval Checker](https://etherscan.io/tokenapprovalchecker) | Free | Same, for Etherscan-family chains |
| [Rabby Wallet](https://rabby.io) | Free | Wallet with pre-sign tx simulation & risk warnings |
| [Blockaid](https://www.blockaid.io) | B2B | Tx simulation/malicious-dApp detection (built into many wallets) |
| [ScamSniffer](https://www.scamsniffer.io) | Free / B2B | Phishing & drainer detection extension |
| [Pocket Universe](https://www.pocketuniverse.app) | Free | Browser extension that simulates txs before signing |

## 9. Threat Intel, Scam & Hack Databases

| Resource | Use it for |
|---|---|
| [Chainabuse](https://www.chainabuse.com) | Community scam/fraud address reports (multi-chain) |
| [OFAC Sanctions Search](https://sanctionssearch.ofac.treas.gov) | Check addresses on the US SDN list |
| [MetaMask eth-phishing-detect](https://github.com/MetaMask/eth-phishing-detect) | Phishing domain blocklist |
| [ScamSniffer scam-database](https://github.com/scamsniffer/scam-database) | Open phishing domain/address list |
| [SlowMist Hacked](https://hacked.slowmist.io) | Historical hack database |
| [DefiLlama Hacks](https://defillama.com/hacks) | Hack amounts, techniques, chains |
| [De.Fi REKT Database](https://de.fi/rekt-database) | Exploits & rug pulls |
| [Rekt News](https://rekt.news) | Post-mortems of major exploits |
| [DeFiHackLabs](https://github.com/SunWeb3Sec/DeFiHackLabs) | Reproduced exploit PoCs in Foundry |
| [SEAL 911](https://securityalliance.org) | Emergency help line for active hacks/drains |

## 10. Smart Contract Security Scanners

### Static analysis & linting (Solidity/EVM)
| Tool | Pricing | Notes |
|---|---|---|
| [Slither](https://github.com/crytic/slither) | OSS | Trail of Bits — the default static analyzer, 90+ detectors |
| [Aderyn](https://github.com/Cyfrin/aderyn) | OSS | Rust-based static analyzer (Cyfrin), fast, audit-report output |
| [Mythril](https://github.com/Consensys/mythril) | OSS | Symbolic execution (the engine behind the now-dead MythX) |
| [Semgrep smart-contract rules](https://github.com/Decurity/semgrep-smart-contracts) | OSS | Pattern rules for Solidity |
| [4naly3er](https://github.com/Picodes/4naly3er) | OSS | Quick automated findings report (common in audit contests) |
| [Solhint](https://github.com/protofire/solhint) | OSS | Linter (style + security rules) |
| [Wake](https://github.com/Ackee-Blockchain/wake) | OSS | Python framework: detectors, fuzzing, testing |

### Fuzzing & formal verification
| Tool | Pricing | Notes |
|---|---|---|
| [Foundry](https://github.com/foundry-rs/foundry) | OSS | Fuzz + invariant testing built in |
| [Echidna](https://github.com/crytic/echidna) | OSS | Property-based fuzzer |
| [Medusa](https://github.com/crytic/medusa) | OSS | Parallel, coverage-guided fuzzer (Go) |
| [Halmos](https://github.com/a16z/halmos) | OSS | Symbolic testing using Foundry tests |
| [hevm](https://github.com/ethereum/hevm) | OSS | Symbolic EVM execution & equivalence checking |
| [Certora Prover](https://github.com/Certora/CertoraProver) | OSS | Formal verification (open-sourced) |
| [Kontrol](https://github.com/runtimeverification/kontrol) | OSS | Formal verification with Foundry (Runtime Verification) |

### Other ecosystems
| Tool | Chain | Notes |
|---|---|---|
| [Trident](https://github.com/Ackee-Blockchain/trident) | Solana | Fuzzing framework for Anchor programs |
| [Sec3 X-ray](https://www.sec3.dev) | Solana | Static analysis for Solana programs |
| [cargo-audit](https://github.com/rustsec/rustsec) | Rust (Solana/NEAR/etc.) | Known-vulnerable dependency check |
| Move Prover | Aptos / Sui | Formal verification built into the Move toolchain |

## 11. Market, DeFi & On-Chain Analytics

| Tool | Pricing | Use it for |
|---|---|---|
| [Dune](https://dune.com) | Freemium | SQL over decoded on-chain data, dashboards, API |
| [Flipside](https://flipsidecrypto.xyz) | Freemium | SQL analytics, AI-assisted queries |
| [Footprint Analytics](https://www.footprint.network) | Freemium | No-code + SQL dashboards |
| [Glassnode](https://glassnode.com) | Freemium | BTC/ETH on-chain metrics |
| [CryptoQuant](https://cryptoquant.com) | Freemium | Exchange flows, miner data |
| [Santiment](https://santiment.net) | Freemium | On-chain + social sentiment |
| [DefiLlama](https://defillama.com) | Free | TVL, fees, yields, stablecoins, hacks |
| [Token Terminal](https://tokenterminal.com) | Freemium | Protocol financials |
| [Artemis](https://www.artemis.xyz) | Freemium | Chain/app fundamentals |
| [Messari](https://messari.io) | Freemium | Research + metrics |
| [L2BEAT](https://l2beat.com) | Free | L2 risk analysis (trust assumptions, upgradeability) |
| [CoinGlass](https://www.coinglass.com) | Freemium | Derivatives, liquidations, funding |
| [ultrasound.money](https://ultrasound.money) | Free | ETH supply/burn |

## 12. MEV & Mempool

| Tool | Pricing | Use it for |
|---|---|---|
| [EigenPhi](https://eigenphi.io) | Freemium | Sandwich/arbitrage/liquidation detection |
| [libMEV](https://libmev.com) | Free | MEV bot & bundle analytics |
| [mevboost.pics](https://mevboost.pics) | Free | Builder/relay market share, censorship stats |
| [Flashbots Transparency](https://transparency.flashbots.net) | Free | MEV-Boost data |
| [Jito Explorer](https://explorer.jito.wtf) | Free | Solana MEV bundles |
| [mempool.space](https://mempool.space) | Free / OSS | Bitcoin mempool & fee market |

## 13. Defunct / Unmaintained

Still referenced in older guides — don't build on these.

| Tool | Status |
|---|---|
| **MythX** (ConsenSys) | Shut down March 31, 2026 — API offline. Use Mythril, Slither, Aderyn instead. |
| **OXT.me** | Offline since April 2024 (servers seized in the Samourai Wallet case). No replacement of equal depth for BTC privacy/graph analysis. |
| **KYCP.org** | Companion to OXT, gone with it. |
| **CipherTrace** (Mastercard) | Armada, Inspector, and Sentry discontinued in March 2024. |
| **BlockSci** | Academic BTC analysis framework — archived/unmaintained. Use GraphSense. |
| **Manticore** | Trail of Bits symbolic executor — no longer actively developed. |
| **Securify2, Oyente, SmartCheck** | Legacy research scanners; outdated Solidity support. |

## 14. Data APIs, Nodes & Self-Hosted Pipelines

### APIs & node providers
| Tool | Pricing | Notes |
|---|---|---|
| [Etherscan API V2](https://docs.etherscan.io) | Freemium | One key across Etherscan-family chains |
| [Alchemy](https://www.alchemy.com) / [Infura](https://www.infura.io) / [QuickNode](https://www.quicknode.com) | Freemium | RPC nodes + enhanced APIs |
| [Helius](https://www.helius.dev) | Freemium | Solana RPC + parsed tx APIs |
| [Moralis](https://moralis.com) | Freemium | Wallet/token/NFT APIs |
| [GoldRush](https://goldrush.dev) (Covalent) | Freemium | Unified multi-chain data API |
| [Bitquery](https://bitquery.io) | Freemium | GraphQL across 40+ chains, money-flow |
| [The Graph](https://thegraph.com) | Freemium | Subgraph indexing |
| [Blockchair API](https://blockchair.com/api) | Freemium | Multi-chain + bulk data dumps |
| [mempool.space API](https://mempool.space/docs/api) | Free | BTC REST/WebSocket |
| [Dune API](https://dune.com) | Freemium | Run saved queries programmatically |
| Google BigQuery public datasets | Pay-per-query | `bigquery-public-data.crypto_*` (BTC, ETH, etc.) |

### Open-source forensics / ETL
| Tool | Notes |
|---|---|
| [GraphSense](https://graphsense.org) | OSS crypto-analytics platform: address clustering, tagging, multi-chain |
| [cryo](https://github.com/paradigmxyz/cryo) | Paradigm — extract EVM data to Parquet/CSV fast |
| [ethereum-etl](https://github.com/blockchain-etl/ethereum-etl) / [bitcoin-etl](https://github.com/blockchain-etl/bitcoin-etl) | Export chain data to CSV/JSON/databases |
| [TrueBlocks](https://trueblocks.io) | Local address-appearance index — full address history without APIs |
| [Otterscan](https://github.com/otterscan/otterscan) | Private local explorer |

## 15. Identity / OSINT Helpers

| Tool | Use it for |
|---|---|
| [ENS App](https://app.ens.domains) | Resolve `.eth` names  addresses, records |
| [Web3.bio](https://web3.bio) | Aggregate ENS, Farcaster, Lens, socials for an address |
| [Etherscan Label Cloud](https://etherscan.io/labelcloud) | Browse labeled addresses (exchanges, hacks, phishing) |
| [Arkham](https://arkm.com) entity pages | Attribution of addresses to entities |

## 16. Learning, CTFs & Bug Bounties

| Resource | Type |
|---|---|
| [Ethernaut](https://ethernaut.openzeppelin.com) | Smart-contract hacking wargame |
| [Damn Vulnerable DeFi](https://www.damnvulnerabledefi.xyz) | DeFi exploit challenges |
| [DeFiHackLabs](https://github.com/SunWeb3Sec/DeFiHackLabs) | Real exploit reproductions |
| [Cyfrin Updraft](https://updraft.cyfrin.io) | Free security & Solidity courses |
| [Code4rena](https://code4rena.com) | Competitive audits |
| [Sherlock](https://www.sherlock.xyz) | Competitive audits |
| [Cantina](https://cantina.xyz) | Audit competitions & bounties |
| [Immunefi](https://immunefi.com) | Largest Web3 bug-bounty platform |

## 17. Investigation Starter Stack

A practical free/freemium workflow for tracing an address or incident:

1. **Identify** — Chain explorer (Etherscan / Solscan / mempool.space / Tronscan) → check labels, first funding source, counterparties.
2. **Attribute** — Arkham + MistTrack + Chainabuse + OFAC search → known entities, scam reports, sanctions.
3. **Graph the flow** — Breadcrumbs or MetaSleuth → follow funds; use bridge explorers (§3) when they hop chains.
4. **Decode suspicious txs** — Phalcon / Tenderly / `cast run` → exactly what a contract call did; decompile unverified code with Dedaub or Heimdall.
5. **Check token/contract risk** — Honeypot.is, Token Sniffer, RugCheck, GoPlus, Bubblemaps.
6. **Scale up** — Dune / Flipside SQL or cryo + local ETL for bulk analysis.
7. **Document** — Screenshot graphs, export tx hashes with timestamps, note block numbers; keep a chain of custody if it might go to law enforcement.

> OPSEC: public explorers log your lookups. For sensitive investigations use Tor-friendly explorers (mempool.space, Blockstream) or self-host (Otterscan, BTC RPC Explorer, GraphSense).

---

<div align="center">

**Author / Gresa Hisa**

</div>
