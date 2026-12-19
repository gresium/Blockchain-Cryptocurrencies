# CRYPTOCURRENCY — A BEGINNER'S INTRODUCTION

**Version:** November 2026
**Who this is for:** Anyone who wants to understand what cryptocurrencies are, where they came from, how the technology works, and how it all fits together, without prior knowledge.

This is an explainer, not investment advice. For keeping crypto safe, see **crypto-self-custody-and-privacy.md** and the scam references. For the cryptography underneath, see **hashing-reference.md** and **encryption-reference.md**.

---

## Contents

1. [What a Cryptocurrency Is](#1-what-a-cryptocurrency-is)
2. [The Problem It Solves](#2-the-problem-it-solves)
3. [A Short History](#3-a-short-history)
4. [How a Blockchain Works](#4-how-a-blockchain-works)
5. [Keys, Addresses and Wallets](#5-keys-addresses-and-wallets)
6. [What a Transaction Is](#6-what-a-transaction-is)
7. [Consensus: How Everyone Agrees](#7-consensus-how-everyone-agrees)
8. [Coins vs Tokens](#8-coins-vs-tokens)
9. [Layers Explained](#9-layers-explained)
10. [The Major Networks](#10-the-major-networks)
11. [What Crypto Is Actually Used For](#11-what-crypto-is-actually-used-for)
12. [Stablecoins, DeFi and NFTs](#12-stablecoins-defi-and-nfts)
13. [Mining and Staking](#13-mining-and-staking)
14. [Risks and Common Myths](#14-risks-and-common-myths)
15. [Glossary](#15-glossary)
16. [Where to Learn More](#16-where-to-learn-more)

---

## 1. What a Cryptocurrency Is

A **cryptocurrency** is digital money that lives on a shared public record instead of inside a bank. No single company or government runs it. Instead, thousands of computers around the world keep identical copies of the same record and agree on what it says.

Three ideas make it work:

| Idea | Plain meaning |
|---|---|
| **Decentralized** | No central authority. The network is run by many independent computers. |
| **Blockchain** | A shared record of every transaction, copied across all those computers, that nobody can quietly edit. |
| **Cryptography** | Maths that lets you prove you own your money and approve payments, without trusting anyone. |

The name comes from **crypto**graphy + **currency**. The "crypto" part is the maths (see hashing-reference.md and encryption-reference.md), not secrecy.

**An analogy.** Imagine a shared notebook that everyone in town has a copy of. Every time someone pays someone else, it's announced, and everyone writes it in their notebook. Because everyone has a copy, no one can cheat by erasing a line or inventing money, the other copies would disagree. A blockchain is that notebook, kept by computers instead of people.

---

## 2. The Problem It Solves

### The double-spend problem
Digital files are easy to copy. If money were just a file, you could pay someone with it and keep a copy to spend again. That's the **double-spend problem**.

Normally a **bank** solves this: it keeps the single official record of who has what, and stops you spending the same money twice. That works, but it means you have to trust the bank, the bank can freeze or reverse things, and it's a single point of control and failure.

Cryptocurrency's breakthrough was solving double-spending **without a central referee**. The shared record plus the agreement rules make sure each coin is spent only once, with no bank in the middle. That was considered an unsolved problem until 2008.

### What that enables
- **Permissionless:** anyone can use it without applying or being approved.
- **Borderless:** it works the same across countries.
- **Censorship-resistant:** no single party can easily block a transaction.
- **Final:** confirmed transactions can't be reversed by a third party.

Those same properties are also why scams and crime use crypto: there's no one to call to undo a payment. The technology is neutral; the trade-off is control versus self-responsibility.

---

## 3. A Short History

| Year | What happened |
|---|---|
| **1980s–1990s** | Early "digital cash" ideas (DigiCash, others). They relied on a central company and faded. The **cypherpunk** movement pushes privacy and cryptography. |
| **2008** | Someone using the name **Satoshi Nakamoto** publishes the **Bitcoin whitepaper**, describing money without a central authority. Their real identity is still unknown. |
| **2009** | The **Bitcoin network goes live.** The first block (the "genesis block") is mined. |
| **2010** | The first real-world purchase: 10,000 BTC for two pizzas. (A famous illustration of how early and cheap it was.) |
| **2011 onward** | Other coins appear ("altcoins"): Litecoin, and privacy-focused and experimental coins. |
| **2015** | **Ethereum** launches, adding **smart contracts**: programs that run on the blockchain. This turns crypto from "just money" into a platform for applications. |
| **2017** | First big boom and bust. A wave of **ICOs** (token fundraisers), many of them scams. |
| **2020–2021** | **DeFi** (financial apps without banks) and **NFTs** (unique digital items) boom. Big institutions start buying Bitcoin. |
| **2022** | A major crash. Several large companies collapse (notably the FTX exchange), wiping out many users. A lesson in custody risk. |
| **2022** | Ethereum switches from mining to **staking** ("the Merge"), cutting its energy use dramatically. |
| **2023–2026** | Regulation matures (EU's MiCA, spot ETFs, reporting rules). **Layer 2** networks grow to make transactions cheaper and faster. Stablecoins become a major everyday use. |

The throughline: it started as electronic cash, then became a general platform for programmable money and applications.

---

## 4. How a Blockchain Works

A **blockchain** is the shared record. Here's how it holds together, step by step.

### Transactions
A transaction says "move this amount from address A to address B", signed by A's owner (Section 5). New transactions are broadcast to the network.

### Blocks
Transactions are grouped into a **block**, roughly a page in the notebook. Each block holds:
- a batch of transactions
- a timestamp
- a **hash** (a unique fingerprint) of the **previous block**

### The chain
Because each block contains the previous block's fingerprint, the blocks form a **chain** in order. This is the key trick:

> If someone changes an old transaction, that block's fingerprint changes, which breaks the next block's reference, which breaks the one after that, and so on. You'd have to redo every block since, on more than half the network's computers, faster than everyone else combined. In practice, that's not feasible.

That's what makes a blockchain **tamper-evident**: you can't quietly rewrite history.

### Copies everywhere (nodes)
A **node** is a computer running the network's software and keeping a copy of the blockchain. Thousands of nodes each hold the full record and check every new block against the rules. If a block is invalid, honest nodes reject it. No single node is in charge.

### Agreement (consensus)
Because there's no central referee, the network needs a way to agree on which new block is the next official one. That's **consensus** (Section 7).

**In one sentence:** a blockchain is a chain of transaction batches, fingerprinted together so they can't be edited, copied across many independent computers that agree on each new batch by shared rules.

---

## 5. Keys, Addresses and Wallets

This is the part that replaces your bank login, and the part people most often get wrong.

| Thing | What it is | Compare to |
|---|---|---|
| **Private key** | A secret number that controls the funds. Whoever has it owns the money. | The master key / your signature |
| **Public key** | Derived from the private key. Used to check your signatures. | Your account's public side |
| **Address** | A shorter code derived from the public key. You share it to receive funds. | Your account number / IBAN |
| **Seed phrase** | 12 or 24 words that back up your private key(s). | The master backup of all your keys |
| **Wallet** | An app or device that stores your keys and signs transactions. It doesn't "hold coins", it holds **keys**. | Your keyring, not your cash |

### How it fits together
1. Your wallet creates a **private key** (a huge random number).
2. From it, maths derives a **public key**, and from that, an **address**.
3. You give out the **address** to receive money.
4. To spend, your wallet uses the **private key** to **sign** the transaction, proving you approved it, without revealing the key itself. (This is a digital signature: see encryption-reference.md, Section 13.)

### The golden rule
**Whoever holds the private key (or the seed phrase) owns the funds.** There's no "forgot password" and no helpline. This is the double edge of crypto:
- **Your keys, your coins:** you're in full control.
- **Lose the keys, lose the coins.** Share the keys, lose the coins.

"**Not your keys, not your coins**" means: if your coins sit on an exchange, the exchange holds the keys, so you're trusting them like a bank. Holding your own keys is called **self-custody** (see crypto-self-custody-and-privacy.md).

---

## 6. What a Transaction Is

A transaction is a signed instruction. When you send crypto:

1. Your wallet builds the transaction (from, to, amount) and **signs** it with your private key.
2. It's **broadcast** to the network.
3. Nodes check it's valid (your signature is correct, you have the funds, you haven't already spent them).
4. It waits in a pool of pending transactions (the **mempool**).
5. It gets included in a **block**.
6. Once in a block, it has **one confirmation**. Each block added after it is another confirmation. More confirmations means more final.

### Fees
You pay a small **fee** to the network to have your transaction processed. When the network is busy, fees rise (you're bidding for limited space in the next block). Fees are why **Layer 2** networks exist (Section 9).

### It's public
Most blockchains are **public**: anyone can see every transaction and address balance (though addresses aren't automatically tied to your name). This is the opposite of a private bank ledger, and it's why privacy takes deliberate effort (see privacy material in the other files).

---

## 7. Consensus: How Everyone Agrees

Without a central referee, how does the network agree on the next block and stop cheating? Two main systems:

### Proof of Work (PoW)
- Computers (**miners**) compete to solve a hard mathematical puzzle. It takes lots of guessing, which takes lots of electricity.
- The first to solve it gets to add the next block and earns a reward.
- Cheating would mean out-computing the entire honest network, which is extremely expensive.
- **Used by:** Bitcoin.
- **Trade-off:** very secure and simple, but energy-hungry.

**Analogy:** a lottery where buying more tickets (electricity and hardware) gives you more chances to win the right to write the next page, and a reward for doing it honestly.

### Proof of Stake (PoS)
- Instead of burning electricity, participants (**validators**) lock up (**stake**) their own coins as a deposit.
- The network picks validators to propose and check blocks, roughly in proportion to their stake.
- If a validator cheats, their staked coins can be taken away (**slashing**). Honesty is cheaper than cheating.
- **Used by:** Ethereum (since 2022) and most newer networks.
- **Trade-off:** far less energy; the economics and fairness are more complex.

**Analogy:** instead of a lottery, everyone puts down a security deposit. You're chosen to write pages based on your deposit, and you lose the deposit if you write lies.

Both aim for the same thing: make honest behaviour the cheapest option, so a decentralized network can agree without trust.

---

## 8. Coins vs Tokens

People use "coin" and "token" loosely, but there's a real difference.

| | Coin | Token |
|---|---|---|
| **Runs on** | Its own blockchain | Another blockchain's platform |
| **Examples** | Bitcoin (BTC), Ether (ETH), Solana (SOL) | USDT, USDC, and most other assets on Ethereum, Solana, etc. |
| **Role** | Usually the network's native money (pays fees, secures the chain) | Created by a smart contract on top of an existing chain |
| **Analogy** | The national currency | A voucher, share or loyalty point issued using that currency's system |

A single blockchain (like Ethereum) can host **thousands of tokens**, all using ETH to pay the network's fees. Creating a token is easy, which is why there are millions of them, and why most are worthless or scams (see memecoin-scams.md).

---

## 9. Layers Explained

"Layers" is how people describe where a piece of the system sits. Think of it like infrastructure: foundations, roads, and the shops built on them.

### Layer 1 (L1): the base blockchains
The main blockchain itself, where transactions are finally settled and security lives.
- **Examples:** Bitcoin, Ethereum, Solana.
- **The problem:** base layers are secure and decentralized but **slow and limited**. Bitcoin handles only a handful of transactions per second; Ethereum not many more. When demand is high, fees spike. This is often called the **blockchain trilemma**: it's hard to be secure, decentralized, and scalable all at once, so L1s usually prioritize the first two.

### Layer 2 (L2): built on top for speed and low cost
Networks that sit **on top of** an L1 to make transactions fast and cheap, while still relying on the L1 for final security.
- They bundle up many transactions off the main chain, then post a compressed summary back to the L1.
- **Examples:** Arbitrum, Optimism, Base and others on Ethereum; the Lightning Network on Bitcoin.
- **Why they matter:** they're how crypto handles everyday-scale activity without huge fees. Most real usage is moving to L2s.

**Analogy:** the L1 is the land registry that permanently records who owns what, slow but authoritative. An L2 is like settling many small deals among yourselves during the day and only recording the net result at the registry once, cheaper and faster, but still anchored to the official record.

### Layer 0 (L0): the connectors underneath
Infrastructure that lets separate blockchains be built and talk to each other.
- **Examples:** Cosmos, Polkadot.
- Think of it as the roads and protocols **between** chains, so value and data can move across networks.

### Layer 3 (L3): the apps (and app-specific chains)
The applications people actually use, and sometimes specialized chains built on top of L2s for one purpose (a game, an exchange).
- **Examples:** a lending app, a game, a trading interface.

### Quick picture

```text
L3  Applications            (the shops and services people use)
L2  Scaling networks        (fast, cheap lanes built on top of L1)
L1  Base blockchains        (secure settlement: Bitcoin, Ethereum, Solana)
L0  Cross-chain foundations (letting chains be built and connected)
```

Not every network uses all four, and the labels are marketing as much as engineering, but this is the mental model people mean.

---

## 10. The Major Networks

A beginner's map, not a ranking.

| Network | Native coin | Known for |
|---|---|---|
| **Bitcoin** | BTC | The first and most secure. "Digital gold": a store of value and settlement network. Simple by design. Proof of Work. |
| **Ethereum** | ETH | The main platform for smart contracts and apps. Huge ecosystem of tokens, DeFi and NFTs. Proof of Stake. |
| **Solana** | SOL | Very fast and cheap, popular for trading and consumer apps. More centralized trade-offs. |
| **Layer 2s on Ethereum** (Arbitrum, Optimism, Base) | varies | Cheap, fast activity secured by Ethereum. |
| **BNB Chain** | BNB | Linked to the Binance exchange; cheap, widely used. |
| **Cosmos / Polkadot** | ATOM / DOT | "Internet of blockchains": connecting many chains (Layer 0 idea). |
| **Monero** | XMR | Privacy by default: hides sender, receiver and amount. |
| **Cardano, Avalanche, Polygon, others** | ADA, AVAX, POL | Other L1/L2 platforms with their own trade-offs. |

Every network makes different choices about the trilemma (Section 9). There's no single "best", only different priorities.

---

## 11. What Crypto Is Actually Used For

Sorting the real uses from the hype.

| Use | What it means | Reality check |
|---|---|---|
| **Store of value** | Holding Bitcoin like "digital gold" against inflation or seizure | Works for some; very volatile |
| **Payments and transfers** | Sending money across borders fast, without a bank | Genuinely useful, especially where banks are slow, costly or unavailable |
| **Stablecoins** | Digital dollars/euros for payments and savings (Section 12) | One of the biggest real uses today, including in countries with unstable currencies |
| **Remittances** | Workers sending money home cheaply | Real, growing use |
| **DeFi** | Lending, borrowing, trading without banks (Section 12) | Powerful but risky and largely unregulated |
| **Access to financial services** | For people without bank accounts | Real promise, uneven in practice |
| **Programmable money** | Payments that happen automatically by code (smart contracts) | The core innovation after Bitcoin |
| **Speculation** | Betting on prices going up | By far the most common actual use, and the most dangerous |
| **Donations and censorship-resistant funding** | Money that can't easily be blocked | Used by both good and bad causes |
| **Crime** | Scams, ransomware, sanctions evasion | A real but minority share; public blockchains are also traceable |

A fair summary: the technology genuinely solves some problems (cross-border value, programmable payments, money where banks fail), while most day-to-day activity is still speculation, and scams are common.

---

## 12. Stablecoins, DeFi and NFTs

Three things you'll hear about constantly.

### Stablecoins
Tokens designed to hold a steady value, usually pegged to a currency like the US dollar (1 token = 1 dollar).
- **Examples:** USDT (Tether), USDC.
- **How:** most are backed by real dollars and assets held in reserve by a company. Some older "algorithmic" ones tried to hold the peg with code alone and **collapsed** (Terra/UST, 2022).
- **Why they matter:** they give you crypto's speed and reach without the wild price swings. They're a huge share of real crypto use, especially for payments and in countries with high inflation.
- **Catch:** you're trusting the issuer actually holds the reserves. That's a bank-like trust, not trustless.

### DeFi (Decentralized Finance)
Financial services (lending, borrowing, trading, earning interest) run by **smart contracts** instead of banks.
- You keep custody of your assets and interact with code directly.
- **Upsides:** open to anyone, no paperwork, transparent, programmable.
- **Downsides:** bugs and hacks drain funds, no safety net, no one to call, and "high yields" are often unsustainable or scams. See the technical and social-engineering scam files.

### NFTs (Non-Fungible Tokens)
Tokens that represent a **unique** item rather than interchangeable money. "Non-fungible" just means each one is one-of-a-kind (unlike a coin, where every unit is the same).
- **Examples:** digital art, collectibles, game items, event tickets, proof of membership.
- The 2021 art/collectible boom was mostly speculative and crashed. The underlying idea (a verifiable unique digital certificate) has quieter, more practical uses: tickets, credentials, ownership records.

---

## 13. Mining and Staking

How new coins are created and networks are secured, explained plainly.

### Mining (Proof of Work)
- Miners run powerful computers that compete to solve the network's puzzle.
- The winner adds the next block and receives **newly created coins plus fees** (the "block reward").
- This is how new Bitcoin enters circulation, and how the network is secured.
- Bitcoin's reward **halves roughly every four years** (the "halving"), so the total supply approaches a fixed cap (21 million BTC). Scarcity is built in.
- **Downside:** it uses a lot of electricity, which is the main environmental criticism.

### Staking (Proof of Stake)
- Instead of hardware and electricity, you lock up coins as a deposit to help validate.
- You earn rewards for honest participation, a bit like interest.
- You can usually **stake** directly (run a validator, which needs technical setup and a minimum amount) or join a **staking pool / service** (easier, but you trust the service).
- **Risks:** your coins may be locked for a time, a dishonest or faulty validator can be **slashed** (lose part of the stake), and "staking" offers from unknown platforms are a common scam wrapper.

Both are the engine room: they're how a decentralized network stays secure and how its money supply is governed by rules instead of a central bank.

---

## 14. Risks and Common Myths

### Real risks
- **Volatility:** prices can swing dramatically. Only risk what you can afford to lose.
- **No safety net:** lose your keys or get scammed, and the money is usually gone for good.
- **Scams everywhere:** see the five scam reference files. Assume unsolicited offers are fraud.
- **Custody risk:** coins on an exchange can be frozen or lost if the exchange fails (FTX, 2022).
- **Irreversibility:** a wrong or tricked transaction can't be undone.
- **Regulatory and tax duties:** gains and income are often taxable; rules differ by country.
- **Complexity:** easy to make expensive mistakes while learning.

### Common myths

| Myth | Reality |
|---|---|
| "Crypto is completely anonymous" | Most blockchains are **public and traceable**. Real privacy takes deliberate effort. |
| "It's only used by criminals" | Crime is a minority share. Most volume is trading, plus growing legitimate payment use. |
| "A wallet stores my coins" | Coins live on the blockchain. A wallet stores your **keys**. |
| "Blockchain can't be hacked" | The core chains are very secure, but **exchanges, apps, smart contracts and users** get hacked constantly. |
| "If it's on a blockchain, it's true" | Blockchains guarantee a record wasn't altered, **not** that what was recorded is honest or that a token has value. |
| "Guaranteed returns / passive income" | No such thing. These phrases are the top scam signals. |
| "I missed out, I need to rush in" | Urgency is how people get hurt. There's no deadline to learn. |

### A sane beginner's approach
1. **Learn before you buy.** Understand keys and self-custody first.
2. **Start tiny.** Only money you can lose completely.
3. **Self-custody** what you keep, with a hardware wallet and a safe seed backup.
4. **Assume every unsolicited message is a scam.**
5. **Keep records** for tax.
6. **No one needs your seed phrase, ever.**

---

## 15. Glossary

| Term | Meaning |
|---|---|
| **Address** | Public code you share to receive funds |
| **Altcoin** | Any cryptocurrency other than Bitcoin |
| **Block** | A batch of transactions added to the chain |
| **Blockchain** | The shared, tamper-evident record of all transactions |
| **Coin** | A cryptocurrency with its own blockchain |
| **Cold wallet** | A wallet kept offline for safety |
| **Confirmation** | A block added on top of your transaction; more means more final |
| **Consensus** | How the network agrees on the next block |
| **DeFi** | Financial apps run by smart contracts, not banks |
| **Fee (gas)** | Payment to the network to process your transaction |
| **Fork** | A change to the rules, sometimes splitting a chain in two |
| **Hot wallet** | A wallet connected to the internet |
| **Mainnet** | The live, real-value network (vs testnet for practice) |
| **Mempool** | The waiting room of unconfirmed transactions |
| **Mining** | Securing a Proof of Work chain and earning new coins |
| **Node** | A computer keeping a full copy of the blockchain |
| **NFT** | A token representing a unique item |
| **Private key** | The secret that controls your funds |
| **Public key** | Derived from the private key; used to verify signatures |
| **Seed phrase** | 12 or 24 words backing up your keys |
| **Smart contract** | A program that runs on a blockchain |
| **Stablecoin** | A token pegged to a steady value like the dollar |
| **Staking** | Locking coins to help secure a Proof of Stake chain and earn rewards |
| **Token** | An asset built on another blockchain's platform |
| **Wallet** | App or device that stores keys and signs transactions |
| **Whitepaper** | The document describing how a project works |

---

## 16. Where to Learn More

- **Bitcoin whitepaper** (bitcoin.org) — short, historic, surprisingly readable.
- **Ethereum.org/learn** — clear beginner material on smart contracts and how Ethereum works.
- **Your country's financial regulator** (Switzerland: FINMA) — consumer warnings and the rules that apply to you.
- **Independent educational sites** rather than exchanges or influencers, who have something to sell you.

### How to learn safely
- Use a **testnet** (a practice network with worthless test coins) to try sending transactions with zero risk.
- Read the **scam reference files** before you touch real money.
- Treat anyone promising profits as a salesperson at best, a scammer at worst.
- Understand **self-custody** (crypto-self-custody-and-privacy.md) before holding any meaningful amount.

**The one thing to remember:** a blockchain proves a record wasn't changed. It does not prove the record is honest, that a coin has value, or that the person messaging you is real. Everything else follows from that.

---

<div align="center">

**Author / Gresa Hisa**

</div>
